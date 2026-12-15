##############################################################################
#
# Name: contact_sheet.py
#
# Function:
#       ContactSheet class: one JPEG of numbered thumbnails of a directory
#       of 16-bit TIFFs, for checking a roll's output at a glance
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
import tifffile
from PIL import Image, ImageDraw


class ContactSheet:
    """Thumbnails in capture-name order, numbered from 1.

    Pixel values are shown as stored (the positives are already gamma
    encoded); no color management.
    """

    CELL = (290, 230)  # width, height of each cell
    THUMB = (280, 210)
    BACKGROUND = (40, 40, 40)
    DECIMATE = 16  # take every Nth pixel before resizing

    def __init__(self, columns: int = 6) -> None:
        self.columns = columns

    def _thumbnail(self, path: pathlib.Path) -> Image.Image:
        pixels = tifffile.imread(path)[:: self.DECIMATE, :: self.DECIMATE]
        if pixels.dtype == np.uint16:
            pixels = pixels >> 8
        image = Image.fromarray(pixels.astype(np.uint8))
        image.thumbnail(self.THUMB)
        return image

    def build(self, paths: list[pathlib.Path]) -> Image.Image:
        cell_w, cell_h = self.CELL
        rows = (len(paths) + self.columns - 1) // self.columns
        sheet = Image.new("RGB", (self.columns * cell_w, rows * cell_h), self.BACKGROUND)
        draw = ImageDraw.Draw(sheet)
        for i, path in enumerate(paths):
            x, y = (i % self.columns) * cell_w, (i // self.columns) * cell_h
            sheet.paste(self._thumbnail(path), (x + 5, y + 5))
            label = f"{i + 1} {path.name.split('_inv')[0].split('_neg')[0]}"
            draw.text((x + 8, y + self.THUMB[1] + 2), label, fill=(255, 255, 255))
        return sheet

    @classmethod
    def main(cls, argv: list[str]) -> int:
        parser = argparse.ArgumentParser(
            description="Make a contact sheet of a directory of TIFFs."
        )
        parser.add_argument("directory", type=pathlib.Path, help="directory of .tif files")
        parser.add_argument("output", type=pathlib.Path, help="output image (.jpg)")
        parser.add_argument(
            "--columns", type=int, default=6, help="thumbnails per row (default: 6)"
        )
        args = parser.parse_args(argv)
        paths = sorted(args.directory.glob("*.tif"))
        if not paths:
            print(f"{args.directory}: no .tif files", file=sys.stderr)
            return 1
        cls(args.columns).build(paths).save(args.output, quality=90)
        print(f"{args.output}: {len(paths)} images")
        return 0


if __name__ == "__main__":
    sys.exit(ContactSheet.main(sys.argv[1:]))
