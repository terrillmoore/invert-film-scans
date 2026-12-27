##############################################################################
#
# Name: app.py
#
# Function:
#       App class: command-line parsing and orchestration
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
import contextlib
import functools
import logging
import pathlib
import sys
from collections.abc import Sequence

import numpy as np
import tifffile

from .__version__ import __version__
from .exiftool import ExifTool
from .flatfield import FlatField
from .grouping import FrameGrouper
from .icc import IccProfile
from .inverter import Inverter
from .pixelshift import PixelShift
from .rawloader import RawLoader
from .readme import ReadmeReader
from .stack import FrameStack
from .tiffwriter import TiffWriter
from .workers import WorkerPool

Job = tuple[list[pathlib.Path], pathlib.Path]  # frames to average, output path


class App:
    """The invert-film-scans application."""

    class Error(Exception):
        """A user error: reported plainly, without a traceback."""

    PROGNAME = "invert-film-scans"
    CLIP_WARNING = 0.95  # warn if the blank's film area reaches this level
    VARIATION_WARNING = 0.05  # warn if rebate varies more than this along an edge (stops)
    NEGATIVE_SUFFIX = "_neg"  # added to names of averaged negatives
    PIXEL_SHIFT_SUFFIXES = (".arw",)  # raw files that can be shots of a set
    TIFF_SUFFIXES = (".tif", ".tiff")
    # warn when a frame's white R/G or B/G is this far from the run's median
    # (natural log; 0.15 is about 16%)
    WHITE_OUTLIER = 0.15
    WHITE_OUTLIER_MIN_FRAMES = 3

    def __init__(self, argv: Sequence[str] | None = None, *, _testing: bool = False) -> None:
        """Parse the command line.

        `_testing` makes on/off options default to None, so tests can tell
        "not given" from "turned off".
        """
        self._argv = list(argv) if argv is not None else sys.argv[1:]
        self._testing = _testing
        self.args = self._parse(self._argv)
        level = max(logging.DEBUG, logging.WARNING - 10 * (self.args.verbose or 0))
        logging.basicConfig(level=level, format="%(levelname)s: %(message)s")
        self.log = logging.getLogger(WorkerPool.LOGGER)
        self.log.setLevel(level)
        self._reference_whites: list[np.ndarray] = []  # from --white-from
        # pixel-shift sets, by the path that stands for the set: the first
        # shot, or --blank as given
        self._sets: dict[pathlib.Path, list[pathlib.Path]] = {}

    # ------------------------------------------------------------------
    # command line
    # ------------------------------------------------------------------
    def _parse(self, argv: list[str]) -> argparse.Namespace:
        off = None if self._testing else False
        p = argparse.ArgumentParser(
            prog=self.PROGNAME,
            description="Invert raw camera captures of color negatives into positive TIFFs.",
            epilog="Use --readme for the full documentation.",
        )
        p.add_argument(
            "negatives",
            nargs="*",
            type=pathlib.Path,
            help="raw negatives, or averaged negatives from --negative-dir",
        )
        p.add_argument(
            "-b", "--blank", type=pathlib.Path, help="raw capture of blank film (required)"
        )
        p.add_argument(
            "-o", "--output-dir", type=pathlib.Path, help="output directory (default: beside input)"
        )
        p.add_argument("--suffix", default="_inv", help="added to output names (default: _inv)")
        p.add_argument(
            "--negative-dir",
            type=pathlib.Path,
            metavar="DIR",
            help="also write each averaged negative, as linear camera RGB, to DIR "
            f"(named with {self.NEGATIVE_SUFFIX})",
        )
        p.add_argument(
            "--overwrite",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="replace existing outputs",
        )
        p.add_argument(
            "--dry-run",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="show what would be done",
        )
        p.add_argument(
            "--skip-metadata",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="don't copy metadata with exiftool",
        )
        p.add_argument(
            "--black-percentile",
            type=float,
            default=0.3,
            metavar="P",
            help="darkest P percent sets black (default: 0.3)",
        )
        p.add_argument(
            "--white-percentile",
            type=float,
            default=99.7,
            metavar="P",
            help="areas above percentile P set white (default: 99.7)",
        )
        p.add_argument(
            "--group-gap",
            type=float,
            default=3.0,
            metavar="SECONDS",
            help="average captures taken within this many seconds of each other "
            "(default: 3; 0 turns averaging off)",
        )
        p.add_argument(
            "--group-size",
            type=int,
            default=0,
            metavar="N",
            help="average each N captures, in capture order, regardless of gaps "
            "(default: 0, group by --group-gap)",
        )
        p.add_argument(
            "--black-at-base",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="map clear base to black, for frames with no real shadows",
        )
        p.add_argument(
            "--white-from",
            action="append",
            default=[],
            type=pathlib.Path,
            metavar="FILE",
            help="take the white balance from this negative (raw, or from "
            "--negative-dir); repeat to average several",
        )
        p.add_argument(
            "--register",
            choices=FrameStack.MODES,
            default="fourier",
            help="how to line up averaged captures: fourier shifts each onto the first "
            f"(accepts up to {FrameStack.MAX_REGISTER:.0f} px); plain adds them as they are "
            f"(accepts up to {FrameStack.MAX_SHIFT:.0f} px) (default: fourier)",
        )
        p.add_argument(
            "--max-shift",
            type=self._positive,
            metavar="PX",
            help="accept captures that moved up to PX pixels from the first of their "
            "group, in place of the --register limit",
        )
        p.add_argument(
            "--ignore-pixel-shift",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="treat the shots of a Sony pixel-shift set as ordinary captures, "
            "in place of combining them",
        )
        p.add_argument(
            "--reverse",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="mirror the positives left to right, for film shot emulsion side up",
        )
        p.add_argument(
            "-j",
            "--jobs",
            type=self._count,
            default=1,
            metavar="N",
            help="work on N negatives at once; each needs its own memory (default: 1)",
        )
        p.add_argument("-v", "--verbose", action="count", default=0, help="more detail")
        p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
        p.add_argument(
            "--readme",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="print the README and exit",
        )
        p.add_argument("--readme-section", metavar="NAME", help="print one README section")
        p.add_argument(
            "--raw",
            action=argparse.BooleanOptionalAction,
            default=off,
            help="with --readme: print Markdown source",
        )
        return p.parse_args(argv)

    # ------------------------------------------------------------------
    # top level
    # ------------------------------------------------------------------
    def run(self) -> int:
        """Run the command; return the exit status."""
        a = self.args
        if a.readme or a.readme_section:
            return self._show_readme()
        if a.blank is None:
            raise self.Error("--blank is required")
        if not a.negatives:
            raise self.Error("no negative files given")
        try:
            inverter = Inverter(a.black_percentile, a.white_percentile)
        except Inverter.Error as e:
            raise self.Error(f"bad percentile settings: {e}") from e

        try:
            grouper = FrameGrouper(a.group_gap, a.group_size)
        except FrameGrouper.Error as e:
            raise self.Error(str(e)) from e

        for path in [a.blank, *a.negatives, *a.white_from]:
            if not path.is_file():
                raise self.Error(f"{path}: file not found")
        exiftool = ExifTool()
        if self._grouping:
            try:
                exiftool.check()
            except ExifTool.Error as e:
                raise self.Error(
                    f"{e}; it reads capture times for averaging; or use --group-gap 0"
                ) from e
        if not a.skip_metadata and not a.dry_run:
            try:
                exiftool.check()
            except ExifTool.Error as e:
                raise self.Error(f"{e}; or use --skip-metadata") from e

        try:
            jobs = self._plan(grouper, exiftool)
        except FrameGrouper.Error as e:
            raise self.Error(str(e)) from e
        if a.jobs > 1:
            self._check_distinct(jobs)
        if a.dry_run:
            for frames, dst in jobs:
                neg = self._negative_path(frames[0])
                also = f" and {neg}" if neg is not None else ""
                names = [s.name for f in frames for s in self._sets.get(f, [f])]
                print(f"{', '.join(names)} -> {dst}{also}")
            return 0

        loader = RawLoader()
        try:
            flat = FlatField.fit(self._load(loader, a.blank))
        except (RawLoader.Error, PixelShift.Error, FlatField.Error) as e:
            raise self.Error(f"blank frame {a.blank}: {e}") from e
        self._check_blank(flat)
        balance = self._white_balance(loader, flat, inverter) if a.white_from else None

        writer = TiffWriter(IccProfile.adobe_rgb_compatible().to_bytes())
        if a.negative_dir is not None:
            try:
                profile = IccProfile.linear_camera(loader.xyz_to_camera(a.blank))
            except RawLoader.Error as e:
                raise self.Error(f"blank frame: {e}") from e
            self._negative_writer = TiffWriter(profile.to_bytes())
        status = 0
        whites: list[tuple[pathlib.Path, np.ndarray]] = []
        no_picture: list[tuple[Job, Inverter.NoPictureError]] = []
        failures = (
            RawLoader.Error, PixelShift.Error, Inverter.Error, ExifTool.Error, OSError,
        )  # fmt: skip
        pool = WorkerPool(a.jobs, self.log.level)
        convert = functools.partial(
            self._process_group,
            loader=loader,
            flat_field=flat,
            inverter=inverter,
            writer=writer,
            exiftool=exiftool,
            balance=balance,
        )
        try:
            with contextlib.closing(pool.map(convert, jobs)) as outcomes:
                for (frames, dst), outcome in zip(jobs, outcomes, strict=True):
                    try:
                        white = outcome.get()
                    except Inverter.NoPictureError as e:
                        no_picture.append(((frames, dst), e))
                        continue
                    except failures as e:
                        self.log.error("%s: %s", frames[0], e)
                        status = 1
                        continue
                    if white is not None:
                        whites.append((frames[0], white))
        except WorkerPool.Error as e:
            raise self.Error(str(e)) from e
        # A frame with no picture gets black at base and white from the
        # --white-from frames, or else from the rest of the run, so that
        # every negative has a positive.
        if self._reference_whites:
            refs = self._reference_whites
            n = len(refs)
            source = f"the {n} --white-from frame{'s' if n > 1 else ''}"
        else:
            refs = [w for _, w in whites]
            source = f"{len(refs)} other frame{'s' if len(refs) > 1 else ''}"
        if no_picture and not refs:
            for (frames, _), e in no_picture:
                self.log.error("%s: %s", frames[0], e)
            status = 1
        elif no_picture:
            white = np.median(refs, axis=0)
            for (frames, dst), e in no_picture:
                self.log.warning(
                    "%s: %s; inverted with black at base and white %s, "
                    "the median white point of %s",
                    frames[0],
                    e,
                    self._fmt(white),
                    source,
                )
                try:
                    convert(frames, dst, endpoints=(np.zeros(3), white))
                except failures as e2:
                    self.log.error("%s: %s", frames[0], e2)
                    status = 1
        if balance is None:
            for i in self._white_outliers([w for _, w in whites]):
                src, w = whites[i]
                self.log.warning(
                    "%s: white point R/G %.2f, B/G %.2f is far from the others in this run; "
                    "the lightest area may not be neutral; re-run it with --white-from",
                    src,
                    w[0] / w[1],
                    w[2] / w[1],
                )
        return status

    @classmethod
    def _white_outliers(cls, whites: list[np.ndarray]) -> list[int]:
        """Return the indexes of whites whose R/G or B/G is far from the median."""
        if len(whites) < cls.WHITE_OUTLIER_MIN_FRAMES:
            return []
        ratios = np.log([[w[0] / w[1], w[2] / w[1]] for w in whites])
        off = np.abs(ratios - np.median(ratios, axis=0)).max(axis=1)
        return [int(i) for i in np.flatnonzero(off > cls.WHITE_OUTLIER)]

    def _load(self, loader: RawLoader, path: pathlib.Path) -> np.ndarray:
        """Load a raw capture, a pixel-shift set, or an averaged negative."""
        if path in self._sets:
            return self._load_set(loader, path)
        if not self._is_tiff(path):
            return loader.load(path)
        try:
            data = tifffile.imread(path)
        except (OSError, ValueError) as e:
            raise self.Error(f"{path}: can't read TIFF: {e}") from e
        if data.dtype != np.uint16 or data.ndim != 3 or data.shape[2] != 3:
            raise self.Error(f"{path}: not a 16-bit RGB TIFF from --negative-dir")
        return data.astype(np.float32) / 65535.0

    def _load_set(self, loader: RawLoader, path: pathlib.Path) -> np.ndarray:
        """Combine the pixel-shift set that `path` stands for."""
        shots = self._sets[path]
        result = PixelShift(loader, self.args.max_shift).load(
            shots, check_movement=path != self.args.blank
        )
        self.log.info(
            "%s: pixel-shift set; shot levels %s, movement %.2f px",
            shots[0],
            "/".join(f"{v:.3f}" for v in result.levels),
            result.moved,
        )
        if result.averaged:
            left_out = "".join(f"; left out shot {n}, which is blurred" for n in result.left_out)
            self.log.warning(
                "%s: the film or camera moved %.2f px during the pixel-shift set; "
                "averaged the shots in place of combining them, which is less sharp%s",
                shots[0],
                result.moved,
                left_out,
            )
        return result.image

    def _is_tiff(self, path: pathlib.Path) -> bool:
        return path.suffix.lower() in self.TIFF_SUFFIXES

    def _white_balance(
        self, loader: RawLoader, flat_field: FlatField, inverter: Inverter
    ) -> np.ndarray:
        """Average the white points' channel ratios of the --white-from frames."""
        logs = []
        for path in self.args.white_from:
            try:
                negative = self._load(loader, path)
                result = inverter.invert(negative, flat_field.evaluate(negative.shape[:2]))
            except (RawLoader.Error, PixelShift.Error, Inverter.Error) as e:
                raise self.Error(f"--white-from {path}: {e}") from e
            logs.append(np.log(result.white / result.white[1]))
            self._reference_whites.append(result.white)
        balance = np.exp(np.mean(logs, axis=0))
        print(
            f"white balance from {len(logs)} frames: "
            f"R/G {balance[0]:.3f}, B/G {balance[2]:.3f}"
        )
        return balance

    def _show_readme(self) -> int:
        reader = ReadmeReader()
        if reader.print(section=self.args.readme_section, raw=bool(self.args.raw)):
            return 0
        print(f"No README section named {self.args.readme_section!r}. Sections:")
        for name in reader.section_names():
            print(f"  {name}")
        return 1

    # ------------------------------------------------------------------
    # steps
    # ------------------------------------------------------------------
    def _output_path(self, src: pathlib.Path) -> pathlib.Path:
        a = self.args
        out_dir = a.output_dir if a.output_dir is not None else src.parent
        return out_dir / f"{self._stem(src)}{a.suffix}.tif"

    def _stem(self, src: pathlib.Path) -> str:
        """Name an output after its source, without the negative's suffix."""
        stem = src.stem
        if self._is_tiff(src) and stem.endswith(self.NEGATIVE_SUFFIX):
            stem = stem[: -len(self.NEGATIVE_SUFFIX)]
        return stem

    def _negative_path(self, src: pathlib.Path) -> pathlib.Path | None:
        if self.args.negative_dir is None:
            return None
        if self._is_tiff(src):
            return None  # already an averaged negative
        return self.args.negative_dir / f"{self._stem(src)}{self.NEGATIVE_SUFFIX}.tif"

    @property
    def _grouping(self) -> bool:
        return self.args.group_gap > 0 or self.args.group_size > 0

    def _needed(self, path: pathlib.Path | None) -> bool:
        return path is not None and (self.args.overwrite or not path.exists())

    def _find_sets(
        self, negatives: list[pathlib.Path], exiftool: ExifTool
    ) -> list[pathlib.Path]:
        """Find the pixel-shift sets; return the negatives, one path per set.

        The other shots of the blank's set are looked for next to it, and
        left out of the negatives.
        """

        def candidates(paths: list[pathlib.Path]) -> list[pathlib.Path]:
            return [p for p in paths if p.suffix.lower() in self.PIXEL_SHIFT_SUFFIXES]

        blank = self.args.blank
        raws = candidates(negatives)
        if self.args.ignore_pixel_shift or not (raws or candidates([blank])):
            return negatives
        try:
            places = exiftool.pixel_shift_shots(raws)
            beside = {}
            if blank in exiftool.pixel_shift_shots(candidates([blank])):
                files = [p for p in sorted(blank.parent.iterdir()) if p.name != blank.name]
                beside = exiftool.pixel_shift_shots([blank, *candidates(files)])
        except ExifTool.Error as e:
            raise self.Error(f"{e}; it finds pixel-shift sets; or use --ignore-pixel-shift") from e

        blank_shots = set()
        if beside:
            group = beside[blank].group
            members = {p: s for p, s in beside.items() if s.group == group}
            self._sets[blank] = self._shots_in_order(members)
            blank_shots = {p.resolve() for p in members}

        groups: dict[str, dict[pathlib.Path, ExifTool.Shot]] = {}
        for path, shot in places.items():
            if path.resolve() not in blank_shots:
                groups.setdefault(shot.group, {})[path] = shot
        first = {}  # group -> the path that stands for it
        for group, members in groups.items():
            shots = self._shots_in_order(members)
            first[group] = shots[0]
            self._sets[shots[0]] = shots

        def keep(path: pathlib.Path) -> bool:
            shot = places.get(path)
            return shot is None or first.get(shot.group) == path

        return [p for p in negatives if keep(p)]

    def _shots_in_order(
        self, members: dict[pathlib.Path, ExifTool.Shot]
    ) -> list[pathlib.Path]:
        """Return the paths of one set in shot order, or raise Error."""
        shots = sorted(members, key=lambda p: members[p].number)
        count = members[shots[0]].count
        need = len(PixelShift.STEPS)
        hint = "or use --ignore-pixel-shift to treat the shots as ordinary captures"
        if count != need:
            raise self.Error(
                f"{shots[0]}: a pixel-shift set of {count} shots; "
                f"only sets of {need} can be combined; {hint}"
            )
        numbers = [members[p].number for p in shots]
        if numbers != list(range(1, need + 1)):
            text = ", ".join(str(n) for n in numbers)
            raise self.Error(
                f"{shots[0]}: incomplete pixel-shift set: need shots 1 to {need} "
                f"once each, found {text}; {hint}"
            )
        return shots

    def _describe(self, frames: list[pathlib.Path]) -> str:
        """Name a group by its first capture, with what it was made from."""
        n = len(frames)
        shots = len(self._sets.get(frames[0], ()))
        if shots:
            made = f"{shots} shots" if n == 1 else f"{n} x {shots} shots"
        elif n > 1:
            made = f"{n} frames"
        else:
            return frames[0].name
        return f"{frames[0].name} ({made})"

    def _plan(self, grouper: FrameGrouper, exiftool: ExifTool) -> list[Job]:
        a = self.args
        blank = a.blank.resolve()
        negatives = []
        for src in a.negatives:
            if src.resolve() == blank:
                self.log.info("%s: the blank frame; skipped", src)
            elif src not in negatives:
                negatives.append(src)
        negatives = self._find_sets(negatives, exiftool)
        averaged = [src for src in negatives if self._is_tiff(src)]
        negatives = [src for src in negatives if not self._is_tiff(src)]
        if not negatives:
            groups = []
        elif self._grouping:
            times = exiftool.capture_times(negatives)
            for src, t in times.items():
                if t is None:
                    self.log.warning("%s: no capture time; not averaged with others", src)
            groups = grouper.group((src, times[src]) for src in negatives)
        else:
            groups = [[src] for src in negatives]
        groups += [[src] for src in averaged]  # already averaged: never grouped

        jobs = []
        for frames in groups:
            dst = self._output_path(frames[0])
            neg = self._negative_path(frames[0])
            for path in (dst, neg):
                if path is not None and path.exists() and not a.overwrite:
                    self.log.warning("%s: exists; skipped (use --overwrite to replace)", path)
            if not (self._needed(dst) or self._needed(neg)):
                continue
            jobs.append((frames, dst))
        return jobs

    def _check_distinct(self, jobs: list[Job]) -> None:
        """Refuse two negatives with one output: they'd be written at once."""
        seen = set()
        for frames, dst in jobs:
            for path in (dst, self._negative_path(frames[0])):
                if path is None:
                    continue
                if path.absolute() in seen:
                    raise self.Error(
                        f"{path}: the output of two negatives; use --jobs 1, or run them apart"
                    )
                seen.add(path.absolute())

    def _check_blank(self, flat: FlatField) -> None:
        peak = flat.peak_level()
        stops = flat.falloff_stops()
        self.log.info(
            "blank: peak level R %.2f G %.2f B %.2f; falloff %.2f/%.2f/%.2f stops",
            *peak,
            *stops,
        )
        if (peak >= self.CLIP_WARNING).any():
            self.log.warning(
                "blank frame is near clipping (peak R %.2f G %.2f B %.2f of full scale); "
                "use less exposure",
                *peak,
            )

    def _process_group(
        self,
        frames: list[pathlib.Path],
        dst: pathlib.Path,
        loader: RawLoader,
        flat_field: FlatField,
        inverter: Inverter,
        writer: TiffWriter,
        exiftool: ExifTool,
        balance: np.ndarray | None,
        endpoints: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray | None:
        """Average a group of captures and invert it; return the white point.

        A capture that doesn't line up with the first (the film moved, or
        it is another picture) stops the run: the grouping or the capture
        went wrong, and splitting the group would hide that.
        """
        stack = FrameStack(
            self._load(loader, frames[0]), self.args.register, self.args.max_shift
        )
        for src in frames[1:]:
            if not stack.add(self._load(loader, src)):
                raise self.Error(
                    f"{src}: {stack.last_reason} of its group, {frames[0].name}; "
                    "check the captures, or adjust --group-gap or --max-shift"
                )
        return self._finish(
            stack, frames, dst, flat_field, inverter, writer, exiftool, balance, endpoints
        )

    def _finish(
        self,
        stack: FrameStack,
        members: list[pathlib.Path],
        dst: pathlib.Path,
        flat_field: FlatField,
        inverter: Inverter,
        writer: TiffWriter,
        exiftool: ExifTool,
        balance: np.ndarray | None,
        endpoints: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray | None:
        negative = stack.mean()
        del stack
        src = members[0]
        neg = self._negative_path(src)
        if self._needed(neg):
            neg.parent.mkdir(parents=True, exist_ok=True)
            self._negative_writer.write(neg, negative)
            if not self.args.skip_metadata:
                exiftool.copy_metadata(src, neg)
            print(f"{src.name} -> {neg}")
        if not self._needed(dst):
            return None
        flat = flat_field.evaluate(negative.shape[:2])
        result = inverter.invert(
            negative, flat, balance, bool(self.args.black_at_base), endpoints
        )
        del negative, flat
        dst.parent.mkdir(parents=True, exist_ok=True)
        positive = result.positive[:, ::-1] if self.args.reverse else result.positive
        writer.write(dst, positive)
        if not self.args.skip_metadata:
            exiftool.copy_metadata(src, dst)

        line = (
            f"{self._describe(members)} -> {dst}: black {self._fmt(result.black)}, "
            f"white {self._fmt(result.white)}"
        )
        line += (
            f", base {self._fmt(result.base_ratio)}, "
            f"rebate varies {result.rebate_variation_stops:.3f} stop along an edge"
        )
        if result.rebate_variation_stops > self.VARIATION_WARNING:
            self.log.warning(
                "%s: rebate varies %.2f stop along an edge after correction; "
                "the blank frame may not fit this frame's setup",
                src,
                result.rebate_variation_stops,
            )
        print(line)
        return result.white

    @staticmethod
    def _positive(text: str) -> float:
        """argparse type: a number above 0."""
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
        if not value > 0:
            raise argparse.ArgumentTypeError(f"must be above 0, not {text}")
        return value

    @staticmethod
    def _count(text: str) -> int:
        """argparse type: a whole number above 0."""
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
        if value < 1:
            raise argparse.ArgumentTypeError(f"must be above 0, not {text}")
        return value

    @staticmethod
    def _fmt(v: np.ndarray) -> str:
        return "/".join(f"{x:.3f}" for x in v)
