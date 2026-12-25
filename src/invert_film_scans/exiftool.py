##############################################################################
#
# Name: exiftool.py
#
# Function:
#       ExifTool class: copies camera metadata from a raw file to an output
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import datetime
import decimal
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
from dataclasses import dataclass


class ExifTool:
    """Run exiftool to copy metadata.

    annotate-film-scans expects the camera's metadata on each scan (it
    moves the camera and capture time to the scanner and scan-date tags),
    so we copy everything from the raw file, unchanged, except the ICC
    profile (the output's own profile must stay) and OWNER_TAGS. Those
    name the camera's owner, who may not be the photographer;
    annotate-film-scans writes the author.
    """

    OWNER_TAGS = ("Artist", "Copyright", "OwnerName")

    class Error(Exception):
        """Raised when exiftool is missing, too old, or fails."""

    @dataclass(frozen=True)
    class Shot:
        """A raw file's place in a Sony pixel-shift set."""

        group: str  # the same for each shot of a set
        number: int  # 1 to count
        count: int

    # exiftool prints "Group 05221203, Shot 1/4 (0x2d7)"
    _SHOT = re.compile(r"Group (\S+), Shot (\d+)/(\d+) \((\w+)\)")

    # Older versions have CVE-2026-151084.
    MIN_VERSION = decimal.Decimal("13.68")
    # Names one older version to accept anyway: a distribution's exiftool
    # with the fix backported still reports the version it started from.
    OK_VARIABLE = "INVERT_FILM_SCANS_EXIFTOOL_OK"

    def __init__(self, program: str = "exiftool") -> None:
        self.program = program
        self._checked: str | ExifTool.Error | None = None

    def check(self) -> str:
        """Return the path to exiftool, or raise Error.

        The first call runs `exiftool -ver` and refuses versions older
        than MIN_VERSION, unless OK_VARIABLE names that version. Later
        calls return the same result without running it again.
        """
        if self._checked is None:
            try:
                self._checked = self._find()
            except self.Error as e:
                self._checked = e
        if isinstance(self._checked, self.Error):
            raise self._checked
        return self._checked

    def _find(self) -> str:
        path = shutil.which(self.program)
        if path is None:
            raise self.Error(f"{self.program}: not found on PATH (install exiftool)")
        result = subprocess.run([path, "-ver"], capture_output=True, text=True)
        text = result.stdout.strip()
        try:
            version = decimal.Decimal(text)
        except decimal.InvalidOperation:
            version = None
        if result.returncode != 0 or version is None or not version.is_finite():
            raise self.Error(f"{path}: can't read exiftool version from {text!r}")
        if version < self.MIN_VERSION:
            if self._override() == version:
                logging.getLogger("invert_film_scans").warning(
                    "%s is exiftool %s, older than %s (CVE-2026-151084); "
                    "used because %s=%s",
                    path, text, self.MIN_VERSION, self.OK_VARIABLE, text,
                )  # fmt: skip
                return path
            raise self.Error(
                f"{path} is exiftool {text}; this program needs "
                f"{self.MIN_VERSION} or later (CVE-2026-151084). If this "
                f"exiftool has the fix, set {self.OK_VARIABLE}={text}"
            )
        return path

    def _override(self) -> decimal.Decimal | None:
        """Return the version OK_VARIABLE names, or None."""
        try:
            return decimal.Decimal(os.environ.get(self.OK_VARIABLE, "").strip())
        except decimal.InvalidOperation:
            return None

    def capture_times(
        self, paths: list[pathlib.Path]
    ) -> dict[pathlib.Path, datetime.datetime | None]:
        """Return each file's capture time (with sub-seconds), or None.

        One exiftool run for all files. Files that exiftool can't read,
        or that carry no DateTimeOriginal, map to None.
        """
        program = self.check()
        out: dict[pathlib.Path, datetime.datetime | None] = dict.fromkeys(paths)
        if not paths:
            return out
        result = subprocess.run(
            [program, "-j", "-q", "-q", "-DateTimeOriginal", "-SubSecTimeOriginal",
             *[str(p) for p in paths]],
            capture_output=True,
            text=True,
        )  # fmt: skip
        try:
            records = json.loads(result.stdout or "[]")
        except json.JSONDecodeError as e:
            raise self.Error(f"can't read exiftool output: {e}") from e
        by_name = {str(p): p for p in paths}
        for rec in records:
            path = by_name.get(rec.get("SourceFile", ""))
            stamp = rec.get("DateTimeOriginal")
            if path is None or not isinstance(stamp, str):
                continue
            try:
                t = datetime.datetime.strptime(stamp.strip(), "%Y:%m:%d %H:%M:%S")
            except ValueError:
                continue
            sub = str(rec.get("SubSecTimeOriginal", "")).strip()
            if sub.isdigit():
                t += datetime.timedelta(seconds=int(sub) / 10 ** len(sub))
            out[path] = t
        return out

    def pixel_shift_shots(self, paths: list[pathlib.Path]) -> dict[pathlib.Path, Shot]:
        """Return the place of each file that belongs to a pixel-shift set.

        One exiftool run for all files. Other files are left out.
        """
        program = self.check()
        if not paths:
            return {}
        result = subprocess.run(
            [program, "-j", "-q", "-q", "-PixelShiftInfo", *[str(p) for p in paths]],
            capture_output=True,
            text=True,
        )
        try:
            records = json.loads(result.stdout or "[]")
        except json.JSONDecodeError as e:
            raise self.Error(f"can't read exiftool output: {e}") from e
        by_name = {str(p): p for p in paths}
        out = {}
        for rec in records:
            path = by_name.get(rec.get("SourceFile", ""))
            m = self._SHOT.fullmatch(str(rec.get("PixelShiftInfo", "")))
            if path is not None and m:
                out[path] = self.Shot(f"{m[1]} {m[4]}", int(m[2]), int(m[3]))
        return out

    def copy_metadata(self, source: pathlib.Path, dest: pathlib.Path) -> None:
        """Copy the tags from source to dest, except the ICC profile and owner."""
        program = self.check()
        result = subprocess.run(
            [
                program,
                "-q",
                "-q",
                "-overwrite_original",
                "-TagsFromFile",
                str(source),
                "-all:all",
                "--ICC_Profile",
                *[f"--{tag}" for tag in self.OWNER_TAGS],
                str(dest),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise self.Error(
                f"exiftool failed copying {source} to {dest}: {result.stderr.strip()}"
            )
