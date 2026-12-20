##############################################################################
#
# Name: inverter.py
#
# Function:
#       Inverter class: turns a flat-fielded negative into a positive by
#       rescaling each channel's density between black and white points
#       read from the same pixels
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, label


@dataclass
class Inversion:
    """Result of inverting one negative."""

    positive: np.ndarray  # H x W x 3 float32, 0..1, gamma-encoded output values
    black: np.ndarray  # density above base mapped to black, per channel
    white: np.ndarray  # density above base mapped to white, per channel
    base_ratio: np.ndarray  # rebate level / blank-frame level, per channel
    rebate_variation_stops: float  # worst variation along one edge's rebate


class Inverter:
    """Invert a negative in the density domain.

    The negative's capture is divided by the blank-frame model, which
    removes the falloff of the lens and light. The frame's own rebate
    then sets the base: dividing by the rebate's level gives
    transmittance relative to this frame's base, and its negative log is
    density above base. The blank's base can differ from the frame's
    (uneven development along the roll, a different exposure), so the
    blank supplies only the shape of the light. Each channel's density
    is then rescaled so that the
    picture's darkest areas become 0 and its lightest become 1; the
    result is written as gamma-encoded values. This matches what
    grain2pixel and similar tools do.

    The black and white points are read from the same pixels in all
    three channels: the lightest and darkest areas by mean density.
    Choosing each channel's own percentiles instead picks different
    objects in different channels and gives a color cast.

    The rebate, the gate and clipped sprocket holes are left out of
    the endpoint search, along with a margin around them (see
    _picture_mask).
    """

    class Error(Exception):
        """Raised for invalid settings."""

    class NoPictureError(Error):
        """Raised when the frame has no picture to read endpoints from."""

    ENDPOINT_GRID = 1024  # bin to about this many cells wide for endpoints
    # Mean density below this is treated as clear base. The base is the
    # clearest rebate; the rest reads up to -log10(BASE_CANDIDATE), about
    # 0.036, above it.
    BASE_DENSITY = 0.04
    GATE_DENSITY = 2.0  # mean density above this is treated as the gate
    CLIP_LEVEL = 0.98
    BASE_FLOOR = 0.7  # rebate may be this much darker than the blank
    BASE_CEILING = 1.4  # brighter than this is a sprocket hole, not film
    BASE_CANDIDATE = 0.92  # film this close to the clearest is rebate
    REBATE_PERCENTILE = 90  # the clearest tiles, ignoring a few strays
    EDGE_MARGIN = 0.025  # margin around rebate and gate, fraction of width
    EDGE_BRIDGE = 0.005  # border areas this close together are one, fraction of width
    TILES = 8

    def __init__(self, black_percentile: float = 0.3, white_percentile: float = 99.7) -> None:
        if not 0 <= black_percentile < white_percentile <= 100:
            raise self.Error(
                f"need 0 <= black percentile ({black_percentile}) < "
                f"white percentile ({white_percentile}) <= 100"
            )
        self.black_percentile = black_percentile
        self.white_percentile = white_percentile

    # ------------------------------------------------------------------
    def invert(
        self,
        negative: np.ndarray,
        flat: np.ndarray,
        white_balance: np.ndarray | None = None,
        black_at_base: bool = False,
        endpoints: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> Inversion:
        """Invert a negative capture, given the blank-frame model.

        Both are H x W x 3 linear camera RGB, 1.0 = white level.
        `white_balance`, if given, sets the white point's channel ratios
        (each channel's white over green's); the frame's own green white
        sets the level. Use it when the frame's lightest area isn't
        neutral. `black_at_base` maps clear base to black instead of the
        frame's darkest area; use it for a frame with no real shadows, such
        as one of only sky. `endpoints`, if given, is (black, white) density
        above base per channel, used in place of the frame's own; the other
        two options are then ignored. Use it for a frame that raises
        NoPictureError.
        """
        clipped = (negative >= self.CLIP_LEVEL).any(-1)
        density = np.divide(negative, flat, dtype=np.float32)
        base_ratio, variation = self._base_match(density, clipped)
        if base_ratio is None or variation is None:
            raise self.Error(
                "no clear rebate found along an edge of the frame; "
                "the base can't be measured"
            )
        density /= base_ratio.astype(np.float32)
        np.clip(density, 1e-4, None, out=density)
        np.log10(density, out=density)
        np.negative(density, out=density)

        if endpoints is not None:
            black, white = (np.asarray(v, dtype=float) for v in endpoints)
        else:
            black, white = self._endpoints(density, clipped)
            if white_balance is not None:
                white = white[1] * np.asarray(white_balance, dtype=float)
            if black_at_base:
                black = np.zeros(3)

        positive = density  # reuse the buffer
        positive -= black.astype(np.float32)
        positive /= (white - black).astype(np.float32)
        np.clip(positive, 0.0, 1.0, out=positive)
        return Inversion(positive, black, white, base_ratio, variation)

    # ------------------------------------------------------------------
    def _endpoints(
        self, density: np.ndarray, clipped: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        h, w, _ = density.shape
        step = max(1, math.ceil(w / self.ENDPOINT_GRID))
        hb, wb = h // step, w // step
        cells = density[: hb * step, : wb * step].reshape(hb, step, wb, step, 3).mean((1, 3))
        clip_cells = clipped[: hb * step, : wb * step].reshape(hb, step, wb, step).any((1, 3))
        mean = cells.mean(-1)
        picture = self._picture_mask(mean, clip_cells)
        if picture.sum() < 100:
            raise self.NoPictureError("no picture area found in the negative")
        values = cells[picture]
        lum = values.mean(-1)
        lo, hi = np.percentile(lum, [self.black_percentile, self.white_percentile])
        black = np.median(values[lum <= lo], 0)
        white = np.median(values[lum >= hi], 0)
        if (white - black <= 0.01).any():
            raise self.NoPictureError("the negative has almost no density range")
        return black.astype(np.float64), white.astype(np.float64)

    # ------------------------------------------------------------------
    def _picture_mask(self, mean: np.ndarray, clipped: np.ndarray) -> np.ndarray:
        """Return the cells that belong to the picture.

        Rebate (clear base), gate (nearly opaque) and sprocket holes
        (clipped) all reach the border of the capture. Their edges are
        soft: an out-of-focus gate, or the edge of the exposed frame,
        fades through every density on the way to the picture. So areas
        connected to the border get a wide margin. Areas inside the
        picture are different: clear base there is a shadow that recorded
        nothing, and belongs to the picture; specks that are opaque or
        clipped are dust or pinholes and get only a small margin.

        The rebate strip often doesn't touch the border itself: the gate
        covers its ends, the gate's soft edge passes through picture
        densities, and the edges of the sprocket holes flare to just above
        clear base. So areas within EDGE_BRIDGE of each other count as one
        when deciding what reaches the border.
        """
        hb, wb = mean.shape
        odd = (mean <= self.BASE_DENSITY) | (mean >= self.GATE_DENSITY) | clipped
        bridge = max(2, round(self.EDGE_BRIDGE * wb))
        labels, _ = label(binary_dilation(odd, iterations=bridge))
        labels[~odd] = 0
        border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        edge = np.isin(labels, np.unique(border[border > 0]))
        specks = odd & ~edge & ((mean >= self.GATE_DENSITY) | clipped)
        margin = max(2, round(self.EDGE_MARGIN * wb))
        bad = binary_dilation(edge, iterations=margin) | binary_dilation(specks, iterations=2)
        return ~bad

    # ------------------------------------------------------------------
    def _base_match(
        self, transmittance: np.ndarray, clipped: np.ndarray
    ) -> tuple[np.ndarray | None, float | None]:
        """Find the rebate and measure it against the blank model.

        The rebate is the clearest film in the frame. A first pass takes,
        in each tile, the brightest half of the unclipped pixels between
        BASE_FLOOR and BASE_CEILING of the blank; anything brighter is a
        sprocket hole that didn't clip. The REBATE_PERCENTILE tile is the
        reference. A second pass repeats this with only the pixels within
        BASE_CANDIDATE of the reference in every channel, so picture
        shadows, which are denser than the base, are left out even when
        the blank reads darker than this frame's base.

        If the blank frame's falloff fits this frame, the rebate tiles
        read about the same; a spread along one edge means it doesn't.
        """
        first = self._tile_levels(transmittance, clipped, self.BASE_FLOOR, self.BASE_CEILING)
        if not first:
            return None, None
        levels = np.array(list(first.values()))
        ref = np.percentile(levels, self.REBATE_PERCENTILE, axis=0)
        tiles = {
            k: v * ref
            for k, v in self._tile_levels(
                transmittance / ref.astype(np.float32),
                clipped,
                self.BASE_CANDIDATE,
                self.BASE_CEILING / ref.max(),
            ).items()
        }
        if not tiles:
            return None, None
        base_ratio = np.median(np.array(list(tiles.values())), 0)

        # Rebate runs along the edges of the frame. Strips along different
        # edges can differ by a fixed amount (the gap between frames, the
        # strip beside the holes), and the film moves in the holder, so only
        # variation along one strip says the blank's falloff doesn't fit.
        # Corner tiles can hold two strips, so they count for neither.
        n = self.TILES
        inner = range(1, n - 1)
        edges = [
            [(0, i) for i in inner],
            [(n - 1, i) for i in inner],
            [(i, 0) for i in inner],
            [(i, n - 1) for i in inner],
        ]
        variation = None
        for edge in edges:
            g = [tiles[k][1] for k in edge if k in tiles]
            if len(g) >= 3:
                v = float(np.log2(max(g) / min(g)))
                variation = v if variation is None else max(variation, v)
        return base_ratio, variation

    # ------------------------------------------------------------------
    def _tile_levels(
        self, transmittance: np.ndarray, clipped: np.ndarray, floor: float, ceiling: float
    ) -> dict[tuple[int, int], np.ndarray]:
        """Return the level of the brightest film in each tile.

        Uses the unclipped pixels above floor in every channel and below
        ceiling in every channel (unclipped sprocket holes), and
        takes the median of the brightest half of them by green. Tiles
        with too few such pixels are left out.
        """
        h, w, _ = transmittance.shape
        n = self.TILES
        th, tw = h // n, w // n
        need = max(20, int(0.01 * th * tw))
        found: dict[tuple[int, int], np.ndarray] = {}
        for ty in range(n):
            for tx in range(n):
                sl = (slice(ty * th, (ty + 1) * th), slice(tx * tw, (tx + 1) * tw))
                t = transmittance[sl]
                ok = ~clipped[sl] & (t.min(-1) > floor) & (t.max(-1) < ceiling)
                if ok.sum() < need:
                    continue
                v = t[ok]
                g = v[:, 1]
                top = g >= np.percentile(g, 50)
                found[(ty, tx)] = np.median(v[top], 0)
        return found
