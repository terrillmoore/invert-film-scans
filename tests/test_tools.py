##############################################################################
#
# Name: test_tools.py
#
# Function:
#       Tests for the measurement scripts in tools/: blank comparison,
#       surge marks, contact sheet
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest
import tifffile

TOOLS = pathlib.Path(__file__).resolve().parent.parent / "tools"


class ToolLoader:
    """Import a script from tools/, which is not a package."""

    @staticmethod
    def load(name: str):
        spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


@pytest.fixture(scope="module")
def compare_blanks():
    return ToolLoader.load("compare_blanks")


@pytest.fixture(scope="module")
def surge_marks():
    return ToolLoader.load("surge_marks")


@pytest.fixture(scope="module")
def contact_sheet():
    return ToolLoader.load("contact_sheet")


class TestCompareBlanks:
    def test_uniform_drop(self, compare_blanks, synthetic):
        first = synthetic.blank
        second = (first * 2.0**-0.04).astype(np.float32)
        result = compare_blanks.BlankComparison(first, second)
        np.testing.assert_allclose(result.shift_stops(), -0.04, atol=0.002)
        tiles = result.tiles()
        assert tiles.shape == (4, 4)
        np.testing.assert_allclose(tiles, -0.04, atol=0.003)

    def test_report_names_both_blanks(self, compare_blanks, synthetic):
        result = compare_blanks.BlankComparison(synthetic.blank, synthetic.blank)
        text = "\n".join(result.report())
        assert "first" in text and "last" in text
        assert "falloff" in text


class TestSurgeMarks:
    H, W, PITCH, HOLE = 200, 600, 60, 20

    def make(self, bump: float):
        """A negative with holes at the top and denser columns under them."""
        h, w = self.H, self.W
        density = np.full((h, w, 3), 0.5)
        under = np.zeros(w, bool)
        for x0 in range(30, w - 30, self.PITCH):
            under[x0 : x0 + self.HOLE] = True
        density[40:120, under, :] += bump
        negative = 10.0**-density
        for x0 in range(30, w - 30, self.PITCH):
            negative[5:15, x0 : x0 + self.HOLE, :] = 1.0
        return negative.astype(np.float32), np.ones((h, w, 3), np.float32)

    def test_finds_holes_and_streak(self, surge_marks):
        negative, flat = self.make(bump=0.02)
        result = surge_marks.SurgeMarks(negative, flat, rows=(25, 105)).measure("top")
        assert result.holes == 9
        assert result.pitch == pytest.approx(self.PITCH, abs=0.5)
        assert result.hole_width == pytest.approx(self.HOLE, abs=1)
        # phase 0 is the hole center: denser there than halfway between holes
        lift = result.residual[0] - result.residual[4]
        np.testing.assert_allclose(lift, 0.02, atol=0.004)

    def test_no_streak(self, surge_marks):
        negative, flat = self.make(bump=0.0)
        result = surge_marks.SurgeMarks(negative, flat, rows=(25, 105)).measure("top")
        np.testing.assert_allclose(result.residual, 0.0, atol=1e-4)

    def test_side_without_holes(self, surge_marks):
        negative, flat = self.make(bump=0.02)
        result = surge_marks.SurgeMarks(negative, flat, rows=(25, 105)).measure("bottom")
        assert result is None

    def test_bottom_counts_from_the_holes(self, surge_marks):
        # the gate covers the bottom of the capture below the holes
        negative, flat = self.make(bump=0.02)
        negative = np.concatenate([negative[::-1], np.full((30, self.W, 3), 0.002, np.float32)])
        flat = np.ones_like(negative)
        result = surge_marks.SurgeMarks(negative, flat, rows=(25, 105)).measure("bottom")
        assert result.holes == 9
        lift = result.residual[0] - result.residual[4]
        np.testing.assert_allclose(lift, 0.02, atol=0.004)

    def framed(self, picture: float, bump: float = 0.0):
        """The negative of make(), with gate and clear strips at both ends."""
        negative, flat = self.make(bump=bump)
        density = -np.log10(negative)
        density[:, :, :] += picture - 0.5
        density[20:, 20:75, :] = 0.01  # clear film between frames
        density[20:, 525:580, :] = 0.01
        density[:, :20, :] = density[:, 580:, :] = 2.5  # gate
        negative = (10.0**-density).astype(np.float32)
        for x0 in range(30, self.W - 30, self.PITCH):
            negative[5:15, x0 : x0 + self.HOLE, :] = 1.0
        return negative, flat

    def test_clear_strips_and_gate_left_out(self, surge_marks):
        negative, flat = self.framed(picture=1.2)
        result = surge_marks.SurgeMarks(negative, flat, rows=(25, 105)).measure("top")
        assert result.columns[0] >= 75 and result.columns[1] <= 525
        np.testing.assert_allclose(result.residual, 0.0, atol=1e-4)

    def test_streak_between_clear_strips(self, surge_marks):
        negative, flat = self.framed(picture=1.2, bump=0.02)
        result = surge_marks.SurgeMarks(negative, flat, rows=(25, 105)).measure("top")
        lift = result.residual[0] - result.residual[4]
        np.testing.assert_allclose(lift, 0.02, atol=0.004)

    def test_blank_uses_clear_film_between_gates(self, surge_marks):
        negative, flat = self.framed(picture=0.01)
        result = surge_marks.SurgeMarks(negative, flat, rows=(25, 105)).measure("top")
        assert result.columns[0] < 75 and result.columns[1] > 525
        np.testing.assert_allclose(result.residual, 0.0, atol=1e-4)


class TestContactSheet:
    def test_layout(self, contact_sheet, tmp_path):
        for i in range(7):
            img = np.full((320, 480, 3), 20000 + 5000 * i, np.uint16)
            tifffile.imwrite(tmp_path / f"_10200{i:02d}_inv.tif", img)
        sheet = contact_sheet.ContactSheet(columns=6).build(sorted(tmp_path.glob("*.tif")))
        cell_w, cell_h = contact_sheet.ContactSheet.CELL
        assert sheet.size == (6 * cell_w, 2 * cell_h)
        # first thumbnail is the image, not the background
        assert sheet.getpixel((10, 10)) == (20000 >> 8,) * 3
