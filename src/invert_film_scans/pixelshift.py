##############################################################################
#
# Name: pixelshift.py
#
# Function:
#       PixelShift class: combines the four raw files of a Sony pixel-shift
#       set into one full-color image
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np

from .rawloader import RawLoader
from .stack import FrameStack


class PixelShift:
    """Combine four captures taken one sensor pixel apart.

    Between shots the camera moves the sensor by one pixel, so that each
    point of the picture falls on one red, two green and one blue
    photosite. Picking those four readings for each pixel gives full color
    with no demosaicing.

    That holds only if nothing else changed between the shots, so load()
    checks two things. The shots' levels are compared, and each shot is
    scaled to their mean: the exposure can differ by 10% from shot to
    shot, which would print a pattern at the pixel pitch, because
    neighboring pixels take a given color from different shots. The
    movement of the picture is measured, and if it is more than
    MAX_RESIDUAL pixels from the sensor's own step, the shots are
    demosaiced, lined up and averaged (FrameStack) in place of being
    combined. The average is less sharp, but free of false color at edges.
    A shot that is blurred, because something moved during its exposure,
    is left out of that average.
    """

    class Error(Exception):
        """Raised when the shots can't make one image."""

    @dataclass
    class Result:
        """An image, and what was measured while making it."""

        image: np.ndarray  # H x W x 3 float32, 1.0 = white level
        levels: list[float]  # each shot's exposure relative to the first
        residuals: list[tuple[float, float]] = field(default_factory=list)
        averaged: bool = False  # True if the shots moved too far to combine
        left_out: list[int] = field(default_factory=list)  # blurred shots, from 1

        @property
        def moved(self) -> float:
            """The largest movement beyond the sensor's own steps, in pixels."""
            return max((max(abs(y), abs(x)) for y, x in self.residuals), default=0.0)

    # How far the picture moves on the sensor, (rows, columns), from the
    # first shot to each shot. Measured on the ILCE-7RM4.
    STEPS = ((0, 0), (-1, 0), (-1, 1), (0, 1))
    MAX_RESIDUAL = 0.25  # pixels
    MAX_LEVEL_RATIO = 1.5  # brightest shot / darkest; beyond this, a bad exposure
    CLIP_LEVEL = 0.999  # photosites at or above this fraction of white are clipped
    MIN_DETAIL = 0.7  # a shot with less than this share of the detail is blurred
    DETAIL_BAND = (0.05, 0.2)  # cycles per pixel; detail is compared here
    BLOCK = 16  # compare levels on blocks this many pixels square
    BLOCK_RANGE = (0.002, 0.9)  # block levels usable for that
    REGION = 1200  # measure movement on a central square this size

    def __init__(self, loader: RawLoader, max_shift: float | None = None) -> None:
        """`max_shift` limits the movement accepted when averaging."""
        self.loader = loader
        self.max_shift = max_shift

    # ------------------------------------------------------------------
    def load(self, paths: list[pathlib.Path], *, check_movement: bool = True) -> Result:
        """Combine a set, given in shot order.

        Use check_movement=False for blank film, which has no detail to
        measure movement by and none to blur.
        """
        if len(paths) != len(self.STEPS):
            raise self.Error(f"{paths[0]}: {len(paths)} shots; need {len(self.STEPS)}")
        mosaics = []
        for path in paths:
            mosaic, colors = self.loader.load_mosaic(path)
            if mosaics and mosaic.shape != mosaics[0].shape:
                raise self.Error(f"{path}: size differs from {paths[0].name}")
            mosaics.append(mosaic)
        try:
            levels = self.levels(mosaics)
        except self.Error as e:
            raise self.Error(f"{paths[0].name}: {e}") from e
        if max(levels) > self.MAX_LEVEL_RATIO * min(levels):
            text = ", ".join(f"{v:.2f}" for v in levels)
            raise self.Error(
                f"{paths[0].name}: the shots' exposures differ too much to combine "
                f"(relative to the first: {text})"
            )
        residuals = self.residuals(mosaics, colors, paths) if check_movement else []
        result = self.Result(np.empty(0), levels, residuals)
        if result.moved > self.MAX_RESIDUAL:
            detail = self.detail(mosaics, colors, residuals)
            del mosaics
            kept = [i for i, share in enumerate(detail) if share >= self.MIN_DETAIL]
            result.image = self._average(paths, kept)
            result.averaged = True
            result.left_out = [i + 1 for i in range(len(paths)) if i not in kept]
        else:
            result.image = self.combine(mosaics, colors, levels)
        return result

    # ------------------------------------------------------------------
    @classmethod
    def levels(cls, mosaics: list[np.ndarray]) -> list[float]:
        """Return each shot's exposure relative to the first.

        The median over blocks of the ratio to the first shot; blocks that
        are clipped or nearly black in any shot don't count.
        """
        n = cls.BLOCK
        h, w = (d // n * n for d in mosaics[0].shape)
        blocks = np.stack(
            [m[:h, :w].reshape(h // n, n, w // n, n).mean((1, 3)) for m in mosaics]
        )
        low, high = cls.BLOCK_RANGE
        usable = (blocks.min(0) > low) & (blocks.max(0) < high)
        if not usable.any():
            raise cls.Error("no area is exposed well enough to compare the shots' levels")
        return [float(np.median(b[usable] / blocks[0][usable])) for b in blocks]

    @classmethod
    def _green(cls, mosaic: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """Return the central square's green, interpolated at red and blue sites.

        The shape is N x N x 3, as FrameStack expects, with green in each
        channel.
        """
        size = [min(d, cls.REGION) // 2 * 2 for d in mosaic.shape]
        y, x = ((d - n) // 2 // 2 * 2 for d, n in zip(mosaic.shape, size, strict=True))
        m = mosaic[y : y + size[0], x : x + size[1]]
        mean = (np.roll(m, 1, 0) + np.roll(m, -1, 0) + np.roll(m, 1, 1) + np.roll(m, -1, 1)) / 4
        green = np.tile(colors == 1, (size[0] // 2, size[1] // 2))
        g = np.where(green, m, mean)[1:-1, 1:-1]  # np.roll wraps at the border
        return np.repeat(g[..., None], 3, axis=2)

    @classmethod
    def residuals(
        cls, mosaics: list[np.ndarray], colors: np.ndarray, paths: list[pathlib.Path]
    ) -> list[tuple[float, float]]:
        """Return each shot's movement beyond the sensor's own step."""
        first = cls._green(mosaics[0], colors)
        out = [(0.0, 0.0)]
        for path, mosaic, (sy, sx) in zip(paths[1:], mosaics[1:], cls.STEPS[1:], strict=True):
            dy, dx, peak = FrameStack.measure_shift(first, cls._green(mosaic, colors))
            if peak < FrameStack.MIN_PEAK:
                raise cls.Error(f"{path}: doesn't match {paths[0].name}, the first shot of its set")
            out.append((dy - sy, dx - sx))
        return out

    @classmethod
    def detail(
        cls,
        mosaics: list[np.ndarray],
        colors: np.ndarray,
        residuals: list[tuple[float, float]],
    ) -> list[float]:
        """Return each shot's share of the picture's fine detail; 1.0 is sharp.

        The shots are lined up, and the detail that each pair has in common
        is measured by their cross-power; noise differs from shot to shot,
        so it doesn't count. The pair with the most in common is taken as
        sharp, and each other shot is compared with those two. In real
        sets, blurred shots measure 0.1 to 0.4, and sharp ones 0.87 or more.
        """
        spectra = []
        for mosaic, step, moved in zip(mosaics, cls.STEPS, residuals, strict=True):
            green = np.log(np.clip(cls._green(mosaic, colors)[..., 1], 1e-4, None))
            h, w = green.shape
            green = (green - green.mean()) * np.outer(np.hanning(h), np.hanning(w))
            fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
            low, high = cls.DETAIL_BAND
            band = (np.hypot(fy, fx) >= low) & (np.hypot(fy, fx) < high)
            ramp = np.exp(2j * np.pi * (fy * (step[0] + moved[0]) + fx * (step[1] + moved[1])))
            spectra.append((np.fft.fft2(green) * ramp)[band])
        s = np.array(spectra)
        common = (s @ s.conj().T).real
        pairs = np.triu(common, 1)
        a, b = np.unravel_index(int(pairs.argmax()), pairs.shape)
        if pairs[a, b] <= 0:
            return [1.0] * len(mosaics)  # no detail in common to judge by
        return [
            1.0 if i in (a, b) else float((common[i, a] + common[i, b]) / (2 * common[a, b]))
            for i in range(len(mosaics))
        ]

    @classmethod
    def combine(
        cls, mosaics: list[np.ndarray], colors: np.ndarray, levels: list[float]
    ) -> np.ndarray:
        """Return the full-color image, in the first shot's position.

        `colors` is the 2 x 2 color pattern at the top left of the mosaic
        (0, 1, 2 for red, green, blue). The top row and right column fall
        outside some of the shots; they repeat their neighbors.
        """
        h, w = mosaics[0].shape
        out = np.zeros((h, w, 3), dtype=np.float32)
        target = float(np.mean(levels))
        for mosaic, level, (dy, dx) in zip(mosaics, levels, cls.STEPS, strict=True):
            # Clipped photosites stay at white, so that clipped areas
            # (sprocket holes) are still recognized as clipped.
            scaled = np.where(mosaic >= cls.CLIP_LEVEL, 1.0, mosaic * (target / level))
            scaled = np.roll(scaled, (-dy, -dx), axis=(0, 1))
            for i in range(2):
                for j in range(2):
                    c = colors[(i + dy) % 2, (j + dx) % 2]
                    share = 0.5 if c == 1 else 1.0  # two green readings, one red, one blue
                    out[i::2, j::2, c] += share * scaled[i::2, j::2]
        out[0] = out[1]
        out[:, -1] = out[:, -2]
        return out

    def _average(self, paths: list[pathlib.Path], kept: list[int]) -> np.ndarray:
        """Demosaic the `kept` shots, line them up, and return their mean."""
        first, *others = kept
        y, x = self.STEPS[first]
        stack = FrameStack(self.loader.load(paths[first]), "fourier", self.max_shift)
        for i in others:
            step = (self.STEPS[i][0] - y, self.STEPS[i][1] - x)
            if not stack.add(self.loader.load(paths[i]), step):
                raise self.Error(f"{paths[i]}: {stack.last_reason} of its set, {paths[first].name}")
        return stack.mean()
