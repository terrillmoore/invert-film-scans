##############################################################################
#
# Name: grouping.py
#
# Function:
#       FrameGrouper class: groups repeated captures of one negative by
#       capture time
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
from collections.abc import Iterable


class FrameGrouper:
    """Group captures taken close together in time.

    Several captures of one negative, averaged, have less sensor noise.
    They are taken a second or two apart; moving the film to the next
    frame takes longer. So frames whose capture times are within `gap`
    seconds of the previous frame belong to one group.

    When the gaps don't separate the negatives, `size` groups a fixed
    number of captures, in capture order, and `gap` is not used.
    """

    class Error(Exception):
        """Raised for invalid settings."""

    def __init__(self, gap_seconds: float, size: int = 0) -> None:
        if gap_seconds < 0:
            raise self.Error(f"group gap must be zero or more seconds, not {gap_seconds}")
        if size < 0:
            raise self.Error(f"group size must be zero or more captures, not {size}")
        self.gap = dt.timedelta(seconds=gap_seconds)
        self.size = size

    def group(
        self, items: Iterable[tuple[pathlib.Path, dt.datetime | None]]
    ) -> list[list[pathlib.Path]]:
        """Return groups of paths, in capture order.

        Frames without a capture time stand alone, after the others.
        """
        items = list(items)
        timed = sorted(((t, p) for p, t in items if t is not None), key=lambda x: x[0])
        untimed = [p for p, t in items if t is None]
        if self.size > 0:
            return self._group_by_count([p for _, p in timed], untimed)

        grouping = self.gap.total_seconds() > 0
        groups: list[list[pathlib.Path]] = []
        last: dt.datetime | None = None
        for t, p in timed:
            if grouping and groups and last is not None and t - last <= self.gap:
                groups[-1].append(p)
            else:
                groups.append([p])
            last = t
        groups.extend([p] for p in untimed)
        return groups

    def _group_by_count(
        self, timed: list[pathlib.Path], untimed: list[pathlib.Path]
    ) -> list[list[pathlib.Path]]:
        if untimed:
            raise self.Error(f"{untimed[0]}: no capture time, so it can't be put in order")
        n = self.size
        if len(timed) % n:
            raise self.Error(
                f"{len(timed)} captures don't divide into groups of {n}; "
                "check for a missing or extra capture"
            )
        return [timed[i : i + n] for i in range(0, len(timed), n)]
