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


def _noisy(img: np.ndarray, seed: int, noise: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img * (1 + noise * rng.standard_normal(img.shape)), 0, 1).astype(np.float32)


def _shifted(img: np.ndarray, dy: float, dx: float, clip: bool = True) -> np.ndarray:
    out = np.empty_like(img)
    for c in range(3):
        f = fourier_shift(np.fft.fft2(img[..., c]), (dy, dx))
        out[..., c] = np.fft.ifft2(f).real
    return np.clip(out, 0, 1) if clip else out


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

    def test_refuses_different_picture(self, synthetic):
        stack = FrameStack(synthetic.negative)
        other = synthetic.negative[::-1, ::-1].copy()
        assert not stack.add(other)
        assert stack.count == 1
        assert "match" in stack.last_reason

    def test_refuses_different_size(self, synthetic):
        stack = FrameStack(synthetic.negative)
        assert not stack.add(synthetic.negative[:-2])
        assert "size" in stack.last_reason


class TestRegistration:
    """With register="fourier", captures are shifted onto the first."""

    def test_default_is_no_registration(self, synthetic):
        assert FrameStack(synthetic.negative).register == "none"

    def test_rejects_unknown_mode(self, synthetic):
        with pytest.raises(FrameStack.Error):
            FrameStack(synthetic.negative, register="bilinear")

    def test_registered_mean_is_sharper(self, synthetic):
        # Not clipped: clipping the ringing at the clipped sprocket holes
        # would make the shift irreversible, which isn't what is tested here.
        truth = synthetic.negative
        shifts = [(0.0, 0.0), (0.45, -0.1), (-0.4, 0.2), (0.3, 0.35)]
        frames = [_shifted(truth, dy, dx, clip=False) for dy, dx in shifts]
        plain = FrameStack(frames[0])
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
