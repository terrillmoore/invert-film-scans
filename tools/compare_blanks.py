##############################################################################
#
# Name: compare_blanks.py
#
# Function:
#       BlankComparison class: compares two captures of blank film from one
#       session (usually the first and last), for light drift and evenness
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

from invert_film_scans.flatfield import FlatField
from invert_film_scans.rawloader import RawLoader


class BlankComparison:
    """Level and shape of two blank captures, and the ratio between them.

    Ratios are in stops (log2 of second over first), over pixels that are
    neither clipped (sprocket holes) nor dark (the gate).
    """

    CLIPPED = 0.95
    DARK = 0.05
    TILES = 4
    MIN_TILE_PIXELS = 1000

    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        if first.shape != second.shape:
            raise ValueError(f"blanks differ in size: {first.shape} and {second.shape}")
        self.first = first
        self.second = second
        self.valid = (
            (first.max(-1) < self.CLIPPED)
            & (second.max(-1) < self.CLIPPED)
            & (first.min(-1) > self.DARK)
            & (second.min(-1) > self.DARK)
        )

    def _stops(self, region: tuple[slice, slice] | None = None) -> np.ndarray:
        """Per-pixel ratio in stops, (n, 3), over valid pixels in region."""
        first, second, valid = self.first, self.second, self.valid
        if region is not None:
            first, second, valid = first[region], second[region], valid[region]
        return np.log2(second[valid] / first[valid])

    def shift_stops(self) -> np.ndarray:
        """Median change from first to second, per channel."""
        return np.median(self._stops(), axis=0)

    def spread_stops(self) -> np.ndarray:
        """2nd to 98th percentile range of the change, per channel."""
        stops = self._stops()
        return np.percentile(stops, 98, axis=0) - np.percentile(stops, 2, axis=0)

    def tiles(self) -> np.ndarray:
        """Median green change in each tile of a TILES x TILES grid."""
        h, w = self.valid.shape
        n = self.TILES
        out = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(n):
                region = (slice(i * h // n, (i + 1) * h // n), slice(j * w // n, (j + 1) * w // n))
                stops = self._stops(region)
                if len(stops) > self.MIN_TILE_PIXELS:
                    out[i, j] = np.median(stops[:, 1])
        return out

    def report(self) -> list[str]:
        lines = []
        for name, blank in (("first", self.first), ("last", self.second)):
            fit = FlatField.fit(blank)
            lines.append(
                f"{name}: peak R/G/B {self._fmt(fit.peak_level())}, "
                f"falloff {self._fmt(fit.falloff_stops())} stops"
            )
        lines.append(
            f"last/first: {self._fmt(self.shift_stops(), signed=True)} stops (median), "
            f"spread {self._fmt(self.spread_stops())} (2nd-98th percentile)"
        )
        lines.append(f"green, last/first in stops, {self.TILES}x{self.TILES} tiles:")
        for row in self.tiles():
            lines.append("  " + " ".join(f"{v:+.3f}" for v in row))
        return lines

    @staticmethod
    def _fmt(values: np.ndarray, signed: bool = False) -> str:
        spec = "+.3f" if signed else ".3f"
        return "/".join(format(v, spec) for v in values)

    @classmethod
    def main(cls, argv: list[str]) -> int:
        parser = argparse.ArgumentParser(
            description="Compare two raw captures of blank film (first and last of a session)."
        )
        parser.add_argument("first", type=pathlib.Path, help="first blank (raw)")
        parser.add_argument("last", type=pathlib.Path, help="last blank (raw)")
        args = parser.parse_args(argv)
        loader = RawLoader()
        result = cls(loader.load(args.first), loader.load(args.last))
        print("\n".join(result.report()))
        return 0


if __name__ == "__main__":
    sys.exit(BlankComparison.main(sys.argv[1:]))
