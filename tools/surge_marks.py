##############################################################################
#
# Name: surge_marks.py
#
# Function:
#       SurgeMarks class: measures density streaks in line with the sprocket
#       holes (surge marks or bromide drag from development)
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
from dataclasses import dataclass

import numpy as np
import tifffile
from scipy.ndimage import uniform_filter1d

from invert_film_scans.flatfield import FlatField
from invert_film_scans.rawloader import RawLoader


@dataclass
class SideResult:
    side: str
    holes: int
    pitch: float  # pixels between hole centers
    hole_width: float  # pixels
    residual: np.ndarray  # (PHASES, 3) density change R/G/B at each phase


class SurgeMarks:
    """Density across the picture, folded on the sprocket-hole pitch.

    The negative is divided by the blank's flat field and turned into
    density. Within a band of rows inside each row of holes (counted from the
    holes' inner edge, so that the gate and rebate stay out), each column's
    mean density, less a running mean one pitch wide, is averaged by its
    position relative to the nearest hole (phase 0 = hole center). Positive at phase
    0 means denser in line with the holes, as surge marks are; bromide drag
    leaves the reverse.
    """

    CLIPPED = 0.98  # any channel at or above this: a sprocket hole
    HOLE_ROWS = 0.25  # holes are within this fraction of the height of each edge
    HOLE_ROW_FILL = 0.05  # rows with at least this fraction clipped hold holes
    HOLE_COLUMN_FILL = 0.3  # columns clipped in this fraction of the hole rows
    PHASES = 8

    def __init__(
        self, negative: np.ndarray, flat: np.ndarray, rows: tuple[int, int] = (100, 700)
    ) -> None:
        self.negative = negative
        self.density = -np.log10(np.clip(negative / flat, 1e-4, None))
        self.clipped = (negative >= self.CLIPPED).any(-1)
        self.rows = rows

    def _hole_rows(self, side: str) -> slice | None:
        h = self.clipped.shape[0]
        edge = max(1, int(self.HOLE_ROWS * h))
        fill = self.clipped.mean(1)
        if side == "top":
            found = np.flatnonzero(fill[:edge] >= self.HOLE_ROW_FILL)
        else:
            found = np.flatnonzero(fill[h - edge :] >= self.HOLE_ROW_FILL) + h - edge
        if len(found) == 0:
            return None
        return slice(found[0], found[-1] + 1)

    def _measure_rows(self, side: str, hole_rows: slice) -> slice:
        near, far = self.rows
        if side == "top":
            return slice(hole_rows.stop + near, hole_rows.stop + far)
        return slice(max(0, hole_rows.start - far), max(0, hole_rows.start - near))

    def measure(self, side: str) -> SideResult | None:
        """Fold the density near one row of holes; None if no holes."""
        hole_rows = self._hole_rows(side)
        if hole_rows is None:
            return None
        in_hole = self.clipped[hole_rows].mean(0) > self.HOLE_COLUMN_FILL
        edges = np.flatnonzero(np.diff(in_hole.astype(int)))
        if in_hole[0]:
            edges = edges[1:]  # a hole cut by the left edge
        starts, ends = edges[::2] + 1, edges[1::2] + 1
        n = min(len(starts), len(ends))
        if n < 3:
            return None
        starts, ends = starts[:n], ends[:n]
        centers = (starts + ends - 1) / 2
        pitch = float(np.median(np.diff(centers)))

        profile = self.density[self._measure_rows(side, hole_rows)].mean(0)  # (w, 3)
        residual = profile - uniform_filter1d(profile, round(pitch), axis=0, mode="nearest")
        x = np.arange(int(centers[0]), int(centers[-1]))
        phase = ((x - centers[0]) / pitch + 0.5 / self.PHASES) % 1
        index = np.minimum((phase * self.PHASES).astype(int), self.PHASES - 1)
        folded = np.array([residual[x[index == k]].mean(0) for k in range(self.PHASES)])
        return SideResult(side, n, pitch, float(np.median(ends - starts)), folded)

    def report(self) -> list[str]:
        lines = []
        for side in ("top", "bottom"):
            result = self.measure(side)
            if result is None:
                lines.append(f"{side}: no sprocket holes found")
                continue
            lines.append(
                f"{side}: {result.holes} holes, pitch {result.pitch:.1f} px, "
                f"hole width {result.hole_width:.1f} px"
            )
            lines.append("  phase (0 = hole center)  density change R/G/B x1000")
            for k, row in enumerate(result.residual):
                center = k / self.PHASES
                values = " ".join(f"{1000 * v:+6.1f}" for v in row)
                lines.append(f"  {center:5.3f}                    {values}")
        return lines

    @classmethod
    def main(cls, argv: list[str]) -> int:
        parser = argparse.ArgumentParser(
            description="Measure density streaks in line with the sprocket holes."
        )
        parser.add_argument("blank", type=pathlib.Path, help="raw capture of blank film")
        parser.add_argument(
            "negative", type=pathlib.Path, help="averaged negative (_neg.tif from --negative-dir)"
        )
        parser.add_argument(
            "--rows",
            default="100:700",
            metavar="NEAR:FAR",
            help="rows to measure, counted into the picture from the inner edge of each "
            "row of holes (default: 100:700)",
        )
        args = parser.parse_args(argv)
        near, far = (int(v) for v in args.rows.split(":"))
        negative = tifffile.imread(args.negative).astype(np.float32) / 65535
        flat = FlatField.fit(RawLoader().load(args.blank)).evaluate(negative.shape[:2])
        print("\n".join(cls(negative, flat, rows=(near, far)).report()))
        return 0


if __name__ == "__main__":
    sys.exit(SurgeMarks.main(sys.argv[1:]))
