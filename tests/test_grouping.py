##############################################################################
#
# Name: test_grouping.py
#
# Function:
#       Tests for FrameGrouper (grouping repeated captures by time) and
#       FrameStack (checking and averaging them)
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import datetime as dt
import pathlib

import numpy as np
import pytest
from scipy.ndimage import fourier_shift

from invert_film_scans.grouping import FrameGrouper
from invert_film_scans.stack import FrameStack

T0 = dt.datetime(2026, 11, 16, 11, 5, 16, 240000)


def _t(seconds: float) -> dt.datetime:
    return T0 + dt.timedelta(seconds=seconds)


def _p(name: str) -> pathlib.Path:
    return pathlib.Path(name)


class TestFrameGrouper:
    def test_groups_by_gap(self):
        items = [
            (_p("a"), _t(0)),
            (_p("b"), _t(1.4)),
            (_p("c"), _t(2.8)),
            (_p("d"), _t(30)),
            (_p("e"), _t(31.2)),
        ]
        groups = FrameGrouper(3.0).group(items)
        assert groups == [[_p("a"), _p("b"), _p("c")], [_p("d"), _p("e")]]

    def test_gap_is_from_previous_frame(self):
        # a long burst stays one group as long as each step is short
        items = [(_p(f"f{i}"), _t(2.0 * i)) for i in range(6)]
        assert FrameGrouper(3.0).group(items) == [[_p(f"f{i}") for i in range(6)]]

    def test_sorts_by_time(self):
        items = [(_p("b"), _t(1)), (_p("a"), _t(0)), (_p("c"), _t(20))]
        assert FrameGrouper(3.0).group(items) == [[_p("a"), _p("b")], [_p("c")]]

    def test_zero_gap_disables_grouping(self):
        items = [(_p("a"), _t(0)), (_p("b"), _t(0.5))]
        assert FrameGrouper(0).group(items) == [[_p("a")], [_p("b")]]

    def test_missing_time_stands_alone(self):
        items = [(_p("a"), _t(0)), (_p("x"), None), (_p("b"), _t(1))]
        groups = FrameGrouper(3.0).group(items)
        assert [_p("x")] in groups
        assert [_p("a"), _p("b")] in groups

    def test_rejects_negative_gap(self):
        with pytest.raises(FrameGrouper.Error):
            FrameGrouper(-1)

    def test_groups_by_count(self):
        # gaps inside a group longer than gaps between groups
        times = [0, 12, 24, 36.5, 48, 60]
        items = [(_p(f"f{i}"), _t(s)) for i, s in enumerate(times)]
        groups = FrameGrouper(3.0, size=3).group(reversed(items))
        assert groups == [[_p("f0"), _p("f1"), _p("f2")], [_p("f3"), _p("f4"), _p("f5")]]

    def test_count_must_divide_frames(self):
        items = [(_p(f"f{i}"), _t(i)) for i in range(7)]
        with pytest.raises(FrameGrouper.Error, match="7 captures.*groups of 3"):
            FrameGrouper(0, size=3).group(items)

    def test_count_needs_capture_times(self):
        items = [(_p("a"), _t(0)), (_p("x"), None)]
        with pytest.raises(FrameGrouper.Error, match="x: no capture time"):
            FrameGrouper(0, size=2).group(items)

    def test_rejects_negative_count(self):
        with pytest.raises(FrameGrouper.Error):
            FrameGrouper(0, size=-1)


def _noisy(img: np.ndarray, seed: int, noise: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img * (1 + noise * rng.standard_normal(img.shape)), 0, 1).astype(np.float32)


def _shifted(img: np.ndarray, dy: float, dx: float, clip: bool = True) -> np.ndarray:
    out = np.empty_like(img)
    for c in range(3):
        f = fourier_shift(np.fft.fft2(img[..., c]), (dy, dx))
        out[..., c] = np.fft.ifft2(f).real
    return np.clip(out, 0, 1) if clip else out


def _texture(
    seed: int,
    contrast: float,
    grain: float = 0.01,
    noise: float = 0.0,
    noise_seed: int = 0,
    n: int = 1024,
) -> np.ndarray:
    """An n x n picture around 0.06 of full scale: smooth detail plus grain.

    The detail and the grain (fixed by `seed`) are the picture; `noise`
    (fixed by `noise_seed`) differs between captures. Phase correlation
    weights all frequencies alike, so it relies on the grain, which, like
    real film grain, reaches high frequencies.
    """
    rng = np.random.default_rng(seed)
    f2 = np.add.outer(np.fft.fftfreq(n) ** 2, np.fft.fftfreq(n) ** 2)
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-f2 / 0.02**2)).real
    field /= field.std()
    img = 0.06 * np.exp(contrast * field + grain * rng.standard_normal((n, n)))
    img = np.repeat(img[..., None], 3, axis=2)
    if noise:
        img = img * (1 + noise * np.random.default_rng(noise_seed).standard_normal(img.shape))
    return np.clip(img, 0, 1).astype(np.float32)


class TestFrameStack:
    def test_measures_subpixel_shift(self, synthetic):
        a = synthetic.negative
        dy, dx, _ = FrameStack.measure_shift(a, _shifted(a, 0.3, -0.2))
        assert dy == pytest.approx(0.3, abs=0.07)
        assert dx == pytest.approx(-0.2, abs=0.07)

    def test_averages_matching_frames(self, synthetic):
        frames = [_noisy(synthetic.negative, s) for s in range(4)]
        stack = FrameStack(frames[0])
        for f in frames[1:]:
            assert stack.add(f)
        assert stack.count == 4
        mean = stack.mean()
        # noise falls by about half
        err1 = np.std(frames[0] - synthetic.negative)
        err4 = np.std(mean - synthetic.negative)
        assert err4 < 0.6 * err1

    def test_refuses_moved_frame(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a)
        assert not stack.add(_shifted(_noisy(synthetic.negative, 2), 2.0, 0.0))
        assert stack.count == 1
        assert "moved" in stack.last_reason

    def test_refuses_different_picture(self):
        a = _texture(1, contrast=0.2)
        stack = FrameStack(a)
        assert not stack.add(_texture(2, contrast=0.2))
        assert stack.count == 1
        assert "match" in stack.last_reason

    def test_accepts_noisy_low_detail_picture(self):
        # Noise lowers the correlation of two captures to about 0.75, as on
        # dense negatives with little detail; the peak still stands far
        # above the surface noise.
        a = _texture(1, contrast=0.05, noise=0.03, noise_seed=10)
        b = _texture(1, contrast=0.05, noise=0.03, noise_seed=11)
        _, _, peak = FrameStack.measure_shift(a, b)
        sa, sb = FrameStack._signature(a), FrameStack._signature(b)
        assert np.corrcoef(sa.ravel(), sb.ravel())[0, 1] < 0.85
        assert peak > 2 * FrameStack.MIN_PEAK
        stack = FrameStack(a)
        assert stack.add(b)

    def test_refuses_different_size(self, synthetic):
        stack = FrameStack(synthetic.negative)
        assert not stack.add(synthetic.negative[:-2])
        assert "size" in stack.last_reason


class TestRegistration:
    """With register="fourier", captures are shifted onto the first."""

    def test_default_is_plain(self, synthetic):
        assert FrameStack(synthetic.negative).register == "plain"

    def test_rejects_unknown_mode(self, synthetic):
        with pytest.raises(FrameStack.Error):
            FrameStack(synthetic.negative, register="bilinear")

    def test_registered_mean_is_sharper(self, synthetic):
        # Not clipped: clipping the ringing at the clipped sprocket holes
        # would make the shift irreversible, which isn't what is tested here.
        truth = synthetic.negative
        shifts = [(0.0, 0.0), (0.45, -0.1), (-0.4, 0.2), (0.3, 0.35)]
        frames = [_shifted(truth, dy, dx, clip=False) for dy, dx in shifts]
        plain = FrameStack(frames[0], register="plain")
        reg = FrameStack(frames[0], register="fourier")
        for f in frames[1:]:
            assert plain.add(f)
            assert reg.add(f)
        inner = (slice(8, -8), slice(8, -8))  # away from the wrapped edges
        err_plain = np.abs(plain.mean() - truth)[inner].mean()
        err_reg = np.abs(reg.mean() - truth)[inner].mean()
        assert err_reg < 0.25 * err_plain

    def test_records_shifts(self, synthetic):
        stack = FrameStack(synthetic.negative, register="fourier")
        assert stack.add(_shifted(synthetic.negative, 0.6, 0.0))
        dy, dx = stack.shifts[1]
        assert dy == pytest.approx(0.6, abs=0.07)
        assert dx == pytest.approx(0.0, abs=0.07)

    def test_fourier_refuses_shift_over_its_limit(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a, register="fourier")
        assert not stack.add(_shifted(_noisy(synthetic.negative, 2), 2.3, 0.0))
        assert "moved" in stack.last_reason

    def test_max_shift_raises_the_limit(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a, register="fourier", max_shift=3.0)
        assert stack.add(_shifted(_noisy(synthetic.negative, 2), 2.3, 0.0))

    def test_max_shift_lowers_the_limit(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a, register="fourier", max_shift=0.5)
        assert not stack.add(_shifted(_noisy(synthetic.negative, 2), 0.8, 0.0))

    def test_max_shift_must_be_positive(self, synthetic):
        with pytest.raises(FrameStack.Error):
            FrameStack(synthetic.negative, max_shift=0.0)

    def test_wrapped_strip_left_out_of_mean(self):
        # In the second capture the film moved 10.4 px up and 6.3 px right.
        # Shifted back down and left, its top rows and right columns hold
        # film from the opposite edges; those pixels must not enter the mean.
        big = _texture(3, contrast=0.3, n=600)
        moved = _shifted(big, -10.4, 6.3)
        first, second = big[40:-40, 40:-40], moved[40:-40, 40:-40]
        stack = FrameStack(first, register="fourier", max_shift=12.0)
        assert stack.add(second)
        mean = stack.mean()
        np.testing.assert_array_equal(mean[:11], first[:11])  # wrapped rows
        np.testing.assert_array_equal(mean[:, -7:], first[:, -7:])  # wrapped columns
        inner = (slice(16, -4), slice(4, -12))
        err = np.abs(mean - first)[inner].max()
        assert err < 0.02 * first[inner].mean()

    def test_plain_accepts_shift_below_its_limit(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a, register="plain")
        assert stack.add(_shifted(_noisy(synthetic.negative, 2), 0.8, 0.0))

    def test_plain_refuses_shift_beyond_its_limit(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a, register="plain")
        assert not stack.add(_shifted(_noisy(synthetic.negative, 2), 1.5, 0.0))
        assert "moved" in stack.last_reason

    def test_accepts_shift_beyond_plain_limit(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a, register="fourier")
        assert stack.add(_shifted(_noisy(synthetic.negative, 2), 1.2, 0.0))
        assert stack.count == 2

    def test_refuses_shift_beyond_register_limit(self, synthetic):
        a = _noisy(synthetic.negative, 1)
        stack = FrameStack(a, register="fourier")
        assert not stack.add(_shifted(_noisy(synthetic.negative, 2), 3.0, 0.0))
        assert "moved" in stack.last_reason


class TestMeasureShift:
    def test_follows_film_past_a_fixed_pattern(self):
        # A pattern fixed on the sensor puts the whole-pixel peak at zero;
        # the film moved a full pixel.
        rng = np.random.default_rng(3)
        n = 512
        f2 = np.add.outer(np.fft.fftfreq(n) ** 2, np.fft.fftfreq(n) ** 2)
        film = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-f2 / 0.08**2)).real
        film *= 0.1 / film.std()
        fixed = 0.004 * rng.standard_normal((n, n))

        def capture(dy: int) -> np.ndarray:
            g = 0.3 * np.exp(np.roll(film, dy, 0) + fixed)
            return np.repeat(g[..., None], 3, axis=2)

        a, b = capture(0), capture(-1)
        product = np.fft.fft2(FrameStack._signature(a)) * np.conj(
            np.fft.fft2(FrameStack._signature(b))
        )
        surface = np.fft.ifft2(product / np.abs(product)).real
        assert surface.argmax() == 0  # the premise
        dy, dx, _ = FrameStack.measure_shift(a, b)
        assert dy == pytest.approx(-1.0, abs=0.07)
        assert dx == pytest.approx(0.0, abs=0.07)
