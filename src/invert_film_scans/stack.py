##############################################################################
#
# Name: stack.py
#
# Function:
#       FrameStack class: checks that repeated captures line up, and
#       averages them
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import numpy as np


class FrameStack:
    """Average repeated captures of one negative.

    Averaging N captures cuts sensor noise by the square root of N, but
    only if the film didn't move between them: a shift blurs the average.
    So each frame is compared with the first before it is added, and
    frames that don't match (the film was advanced, or it is a different
    picture) are refused.

    The match test is the height of the phase-correlation peak in standard
    deviations of the rest of the correlation surface. Noise lowers the
    correlation of two captures of a dense, low-detail negative to 0.7 or
    so, but the peak still stands far above the noise: 80 to 160 on 1024 px
    squares of real captures, against 9 to 12 for adjacent negatives (fixed
    patterns common to every capture, such as the falloff, keep that above
    chance).

    With register="plain", frames are added as they are, and frames that
    moved more than MAX_SHIFT pixels are refused. With register="fourier",
    each frame is first shifted onto the first by the measured sub-pixel
    shift, using a phase ramp on its Fourier transform; that keeps all
    detail up to Nyquist (bilinear resampling would lose more than the
    shift does), but wraps a strip around the edges and can ring at hard
    edges. The wrapped strip, and WRAP_MARGIN pixels beyond it where the
    wrap rings, are left out of the mean: each pixel is averaged over the
    frames that hold real film there, and the first frame holds it
    everywhere. Frames that moved more than MAX_REGISTER pixels are
    refused.

    max_shift, if given, replaces MAX_SHIFT or MAX_REGISTER.
    """

    class Error(Exception):
        """Raised for a bad registration mode."""

    MODES = ("fourier", "plain")
    MAX_SHIFT = 1.0  # pixels, plain
    MAX_REGISTER = 2.0  # pixels, fourier
    WRAP_MARGIN = 2  # pixels past a wrapped strip also left out (ringing)
    MIN_PEAK = 30.0  # correlation peak / surface noise below this: not the same picture
    PEAK_EXCLUDE = 5  # pixels around the peak left out of the surface noise
    MAX_RECENTER = 20  # moves of the fine search (0.75 pixel each at most)
    REGION = 1024  # compare a central square at most this size

    def __init__(
        self, first: np.ndarray, register: str = "plain", max_shift: float | None = None
    ) -> None:
        if register not in self.MODES:
            raise self.Error(f"unknown registration {register!r}; use one of {self.MODES}")
        if max_shift is not None and max_shift <= 0:
            raise self.Error(f"max_shift must be above 0, not {max_shift}")
        self.register = register
        if max_shift is not None:
            self.limit = float(max_shift)
        else:
            self.limit = self.MAX_REGISTER if register == "fourier" else self.MAX_SHIFT
        self._sum = first.astype(np.float32)
        self._count = np.ones(first.shape[:2], dtype=np.float32)
        self._ref = self._signature(first)
        self.count = 1
        self.shifts: list[tuple[float, float]] = [(0.0, 0.0)]
        self.last_reason = ""

    # ------------------------------------------------------------------
    @classmethod
    def _signature(cls, img: np.ndarray) -> np.ndarray:
        """Log of the green channel in a central square, windowed."""
        h, w = img.shape[:2]
        n = min(h, w, cls.REGION)
        y0, x0 = (h - n) // 2, (w - n) // 2
        g = np.log(np.clip(img[y0 : y0 + n, x0 : x0 + n, 1].astype(np.float64), 1e-4, None))
        g -= g.mean()
        win = np.outer(np.hanning(n), np.hanning(n))
        return g * win

    @staticmethod
    def _upsampled_dft(
        data: np.ndarray, size: int, factor: int, offsets: tuple[float, float]
    ) -> np.ndarray:
        """Inverse DFT of `data` on a fine grid, without padding the array.

        Evaluates a size x size patch at 1/factor pixel spacing, starting
        `offsets` (in fine-grid units) before zero, by matrix
        multiplication (Guizar-Sicairos, Thurman and Fienup, Opt. Lett. 33,
        156, 2008; the same arrangement as scikit-image).
        """
        out = data
        for axis_len, offset in reversed(list(zip(data.shape, offsets, strict=True))):
            kernel = (np.arange(size) - offset)[:, None] * np.fft.fftfreq(axis_len, factor)
            out = np.tensordot(np.exp(-2j * np.pi * kernel), out, axes=(1, -1))
        return out

    @classmethod
    def _shift(cls, ref: np.ndarray, sig: np.ndarray) -> tuple[float, float, float]:
        """Return (dy, dx, peak): the shift of sig relative to ref.

        Phase correlation finds the whole-pixel peak; the cross-power,
        upsampled 20 times around it, refines it to about 0.05 pixel. The
        fine search covers 0.75 pixel each way, and moves on while its
        best point is on its border: a pattern fixed on the sensor can put
        the whole-pixel peak a pixel or more from the film's shift.
        `peak` is the height of the phase-correlation peak above the mean
        of the rest of the surface, in standard deviations of that rest.
        """
        product = np.fft.fft2(ref) * np.conj(np.fft.fft2(sig))
        c = np.fft.ifft2(product / (np.abs(product) + 1e-12)).real
        peak = np.array(np.unravel_index(int(c.argmax()), c.shape), dtype=np.float64)
        dims = np.array(c.shape)
        rest = np.ones(c.shape, dtype=bool)
        k = cls.PEAK_EXCLUDE
        rows = (np.arange(-k, k + 1) + int(peak[0])) % c.shape[0]
        cols = (np.arange(-k, k + 1) + int(peak[1])) % c.shape[1]
        rest[np.ix_(rows, cols)] = False
        height = float((c.max() - c[rest].mean()) / c[rest].std())
        peak[peak > dims // 2] -= dims[peak > dims // 2]  # shift that registers sig to ref

        factor = 20
        size = int(np.ceil(factor * 1.5))
        center = np.trunc(size / 2.0)
        register = peak
        for _ in range(cls.MAX_RECENTER):
            offsets = center - register * factor
            fine = np.abs(
                np.conj(cls._upsampled_dft(np.conj(product), size, factor, tuple(offsets)))
            )
            fpeak = np.array(np.unravel_index(int(fine.argmax()), fine.shape), dtype=np.float64)
            register = register + (fpeak - center) / factor
            if ((fpeak > 0) & (fpeak < size - 1)).all():
                break
        return float(-register[0]), float(-register[1]), height

    @classmethod
    def measure_shift(cls, ref: np.ndarray, img: np.ndarray) -> tuple[float, float, float]:
        """Return (dy, dx, peak): how far img is shifted from ref.

        Shift in pixels; `peak` (see _shift) is above MIN_PEAK for the same
        picture.
        """
        return cls._shift(cls._signature(ref), cls._signature(img))

    # ------------------------------------------------------------------
    def add(self, img: np.ndarray, expected: tuple[float, float] = (0.0, 0.0)) -> bool:
        """Add a frame if it lines up with the first; return whether it did.

        `expected` is a shift made on purpose (the sensor's step in a
        pixel-shift set); the limit applies to movement beyond it.
        """
        if img.shape != self._sum.shape:
            self.last_reason = f"size {img.shape} differs from {self._sum.shape}"
            return False
        dy, dx, peak = self._shift(self._ref, self._signature(img))
        if peak < self.MIN_PEAK:
            self.last_reason = (
                f"doesn't match the first frame (correlation peak {peak:.0f} times "
                f"the noise; same picture needs {self.MIN_PEAK:.0f})"
            )
            return False
        my, mx = dy - expected[0], dx - expected[1]
        if max(abs(my), abs(mx)) > self.limit:
            self.last_reason = f"moved {my:+.1f}, {mx:+.1f} pixels from the first frame"
            return False
        if self.register == "fourier":
            img = self.fourier_shift(img, -dy, -dx)
            valid = self._unwrapped(img.shape[:2], -dy, -dx)
            self._sum[valid] += img[valid]
            self._count[valid] += 1
        else:
            self._sum += img
            self._count += 1
        self.count += 1
        self.shifts.append((dy, dx))
        self.last_reason = ""
        return True

    @classmethod
    def _unwrapped(cls, shape: tuple[int, int], dy: float, dx: float) -> np.ndarray:
        """Return the pixels that hold real film after a move by (dy, dx).

        A move down by dy brings the bottom rows round to the top; those
        rows, and WRAP_MARGIN more, are not real film. Likewise for the
        other edges. A zero move wraps nothing.
        """
        valid = np.ones(shape, dtype=bool)
        for axis, d in ((0, dy), (1, dx)):
            n = int(np.ceil(abs(d))) + cls.WRAP_MARGIN if d else 0
            if n == 0:
                continue
            edge = slice(0, n) if d > 0 else slice(shape[axis] - n, shape[axis])
            index = (edge, slice(None)) if axis == 0 else (slice(None), edge)
            valid[index] = False
        return valid

    @staticmethod
    def fourier_shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
        """Return img (H x W x C) moved by (dy, dx) pixels, by a phase ramp.

        Content leaving one edge comes back at the opposite edge.
        """
        h, w = img.shape[:2]
        ramp = np.exp(
            -2j * np.pi * (np.fft.fftfreq(h)[:, None] * dy + np.fft.rfftfreq(w)[None, :] * dx)
        )
        out = np.empty(img.shape, dtype=np.float32)
        for c in range(img.shape[2]):
            out[..., c] = np.fft.irfft2(np.fft.rfft2(img[..., c]) * ramp, s=(h, w))
        return out

    def mean(self) -> np.ndarray:
        return self._sum / self._count[..., None]
