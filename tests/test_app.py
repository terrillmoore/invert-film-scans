##############################################################################
#
# Name: test_app.py
#
# Function:
#       Tests for the App class: options, README display, and runs on
#       synthetic captures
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
import logging
import os
import pathlib

import numpy as np
import pytest
import tifffile

from invert_film_scans import __version__
from invert_film_scans.app import App
from invert_film_scans.exiftool import ExifTool
from invert_film_scans.rawloader import RawLoader

GX85_XYZ_TO_CAMERA = np.array(
    [[0.7771, -0.302, -0.0629], [-0.4029, 1.195, 0.2345], [-0.0821, 0.1977, 0.6119]]
)
REAL_CHECK = ExifTool.check
BOOLEANS = [
    "overwrite", "dry_run", "skip_metadata", "readme", "raw", "black_at_base",
    "ignore_pixel_shift", "reverse",
]  # fmt: skip


class TestOptions:
    def test_defaults(self):
        a = App(["-b", "blank.RW2", "n1.RW2", "n2.RW2"]).args
        assert a.blank == pathlib.Path("blank.RW2")
        assert a.negatives == [pathlib.Path("n1.RW2"), pathlib.Path("n2.RW2")]
        assert a.output_dir is None
        assert a.suffix == "_inv"
        assert a.black_percentile == 0.3
        assert a.white_percentile == 99.7
        assert a.verbose == 0
        assert a.readme_section is None
        assert a.group_gap == 3.0
        assert a.group_size == 0
        assert a.negative_dir is None
        assert a.white_from == []
        assert a.register == "fourier"
        assert a.max_shift is None
        for name in BOOLEANS:
            assert getattr(a, name) is False

    def test_long_forms(self):
        a = App(
            [
                "--blank", "b.RW2", "--output-dir", "out", "--suffix", "_x",
                "--black-percentile", "1", "--white-percentile", "99", "-vv", "n.RW2",
            ]
        ).args  # fmt: skip
        assert a.blank == pathlib.Path("b.RW2")
        assert a.output_dir == pathlib.Path("out")
        assert a.suffix == "_x"
        assert a.black_percentile == 1.0
        assert a.white_percentile == 99.0
        assert a.verbose == 2

    def test_register_choices(self, capsys):
        assert App(["--register", "plain"]).args.register == "plain"
        with pytest.raises(SystemExit):
            App(["--register", "bilinear"])

    def test_max_shift(self, capsys):
        assert App(["--max-shift", "12"]).args.max_shift == 12.0
        for bad in ("0", "-1", "x"):
            with pytest.raises(SystemExit):
                App(["--max-shift", bad])

    @pytest.mark.parametrize("name", BOOLEANS)
    def test_boolean_forms(self, name):
        flag = "--" + name.replace("_", "-")
        assert getattr(App([flag], _testing=True).args, name) is True
        no_flag = "--no-" + name.replace("_", "-")
        assert getattr(App([no_flag], _testing=True).args, name) is False
        assert getattr(App([], _testing=True).args, name) is None

    def test_version(self, capsys):
        with pytest.raises(SystemExit) as e:
            App(["--version"]).args  # noqa: B018 -- allow bare attribute access; parsing exits
        assert e.value.code == 0
        assert __version__ in capsys.readouterr().out

    def test_requires_blank(self):
        with pytest.raises(App.Error, match="--blank"):
            App(["n.RW2"]).run()

    def test_requires_negatives(self):
        with pytest.raises(App.Error, match="negative"):
            App(["-b", "b.RW2"]).run()

    def test_rejects_bad_percentiles(self, tmp_path):
        with pytest.raises(App.Error, match="percentile"):
            App(["-b", "b", "--black-percentile", "50", "--white-percentile", "10", "n"]).run()


class TestReadme:
    def test_section_raw(self, capsys):
        assert App(["--readme-section", "usage", "--raw"]).run() == 0
        assert "--blank" in capsys.readouterr().out

    def test_whole_raw(self, capsys):
        assert App(["--readme", "--raw"]).run() == 0
        assert capsys.readouterr().out.startswith("# Invert Film Scans")

    def test_unknown_section(self, capsys):
        assert App(["--readme-section", "nope"]).run() == 1
        assert "capture" in capsys.readouterr().out


class _Captures:
    """Serve synthetic captures in place of decoding raw files."""

    def __init__(self, files: dict[str, np.ndarray]) -> None:
        self.files = files
        self.loaded: list[str] = []

    def load(self, path):
        name = pathlib.Path(path).name
        self.loaded.append(name)
        if name not in self.files:
            raise RawLoader.Error(f"{path}: can't decode raw file")
        return self.files[name]


@pytest.fixture
def captures(monkeypatch, synthetic, tmp_path):
    files = {"blank.RW2": synthetic.blank, "neg1.RW2": synthetic.negative}
    for name in files:
        (tmp_path / name).write_bytes(b"raw")
    cap = _Captures(files)
    cap.times = {}  # name -> capture time; missing names have none
    monkeypatch.setattr(RawLoader, "load", lambda self, p: cap.load(p))
    monkeypatch.setattr(RawLoader, "xyz_to_camera", lambda self, p: GX85_XYZ_TO_CAMERA)
    monkeypatch.setattr(ExifTool, "check", lambda self: "exiftool")
    monkeypatch.setattr(
        ExifTool,
        "capture_times",
        lambda self, paths: {p: cap.times.get(pathlib.Path(p).name) for p in paths},
    )
    return cap


def _burst(captures, synthetic, tmp_path, frames, start=0.0, step=1.2):
    """Add noisy repeat captures of the synthetic negative, `step` s apart."""
    rng = np.random.default_rng(7)
    for i, (name, img) in enumerate(frames):
        base = synthetic.negative if img is None else img
        noisy = base * (1 + 0.01 * rng.standard_normal(base.shape)).astype(np.float32)
        captures.files[name] = np.clip(noisy, 0, 1).astype(np.float32)
        captures.times[name] = dt.datetime(2026, 11, 16, 11, 5) + dt.timedelta(
            seconds=start + i * step
        )
        (tmp_path / name).write_bytes(b"raw")


def _run(tmp_path, *extra: str) -> int:
    return App(["-b", str(tmp_path / "blank.RW2"), "--skip-metadata", *extra]).run()


class TestRun:
    def test_writes_positive(self, tmp_path, captures, synthetic, capsys):
        assert _run(tmp_path, str(tmp_path / "neg1.RW2")) == 0
        out = tmp_path / "neg1_inv.tif"
        data = tifffile.imread(out)
        assert data.shape == synthetic.negative.shape
        assert data.dtype == np.uint16
        text = capsys.readouterr().out
        assert "neg1_inv.tif" in text
        assert "base" in text

    def test_output_dir_and_suffix(self, tmp_path, captures):
        dest = tmp_path / "out" / "deeper"
        assert _run(tmp_path, "-o", str(dest), "--suffix", "_p", str(tmp_path / "neg1.RW2")) == 0
        assert (dest / "neg1_p.tif").is_file()

    def test_dry_run_decodes_nothing(self, tmp_path, captures, capsys):
        assert _run(tmp_path, "--dry-run", str(tmp_path / "neg1.RW2")) == 0
        assert captures.loaded == []
        assert not (tmp_path / "neg1_inv.tif").exists()
        assert "neg1_inv.tif" in capsys.readouterr().out

    def test_skips_existing_without_overwrite(self, tmp_path, captures, caplog):
        out = tmp_path / "neg1_inv.tif"
        out.write_bytes(b"old")
        assert _run(tmp_path, str(tmp_path / "neg1.RW2")) == 0
        assert out.read_bytes() == b"old"
        assert "exists" in caplog.text

    def test_overwrite(self, tmp_path, captures):
        out = tmp_path / "neg1_inv.tif"
        out.write_bytes(b"old")
        assert _run(tmp_path, "--overwrite", str(tmp_path / "neg1.RW2")) == 0
        assert out.read_bytes() != b"old"

    def test_blank_in_negatives_is_skipped(self, tmp_path, captures):
        assert _run(tmp_path, str(tmp_path / "blank.RW2"), str(tmp_path / "neg1.RW2")) == 0
        assert not (tmp_path / "blank_inv.tif").exists()
        assert (tmp_path / "neg1_inv.tif").exists()

    def test_missing_negative_is_an_error(self, tmp_path, captures):
        with pytest.raises(App.Error, match="missing.RW2"):
            _run(tmp_path, str(tmp_path / "missing.RW2"))

    def test_bad_negative_continues(self, tmp_path, captures, caplog):
        (tmp_path / "bad.RW2").write_bytes(b"raw")
        assert _run(tmp_path, str(tmp_path / "bad.RW2"), str(tmp_path / "neg1.RW2")) == 1
        assert (tmp_path / "neg1_inv.tif").exists()
        assert "bad.RW2" in caplog.text

    def test_warns_when_blank_near_clipping(self, tmp_path, captures, synthetic, caplog):
        captures.files["blank.RW2"] = np.clip(synthetic.blank * 1.4, 0, 1)
        caplog.set_level(logging.WARNING)
        _run(tmp_path, str(tmp_path / "neg1.RW2"))
        assert "clipping" in caplog.text

    def test_warns_when_blank_does_not_fit(self, tmp_path, captures, synthetic, caplog):
        w = synthetic.negative.shape[1]
        tilt = np.linspace(0.8, 1.15, w, dtype=np.float32)[None, :, None]
        captures.files["neg1.RW2"] = synthetic.negative * tilt
        caplog.set_level(logging.WARNING)
        _run(tmp_path, str(tmp_path / "neg1.RW2"))
        assert "rebate" in caplog.text

    def test_frame_without_rebate_fails(self, tmp_path, captures, synthetic, caplog):
        neg = np.where(synthetic.holes[..., None], synthetic.negative, synthetic.negative * 0.5)
        captures.files["neg1.RW2"] = neg.astype(np.float32)
        assert _run(tmp_path, str(tmp_path / "neg1.RW2")) == 1
        assert not (tmp_path / "neg1_inv.tif").exists()
        assert "no clear rebate" in caplog.text

    def test_copies_metadata(self, tmp_path, captures, monkeypatch):
        calls = []
        monkeypatch.setattr(ExifTool, "check", lambda self: "exiftool")
        monkeypatch.setattr(ExifTool, "copy_metadata", lambda self, s, d: calls.append((s, d)))
        rc = App(["-b", str(tmp_path / "blank.RW2"), str(tmp_path / "neg1.RW2")]).run()
        assert rc == 0
        assert calls == [(tmp_path / "neg1.RW2", tmp_path / "neg1_inv.tif")]

    @staticmethod
    def _old_exiftool(tmp_path, monkeypatch) -> pathlib.Path:
        """Put an exiftool 13.55 stand-in first on PATH; return its run log."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        log = tmp_path / "exiftool-runs.log"
        prog = bin_dir / "exiftool"
        prog.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\necho 13.55\n')
        prog.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setattr(ExifTool, "check", REAL_CHECK)
        return log

    def test_old_exiftool_stops_run(self, tmp_path, captures, monkeypatch):
        self._old_exiftool(tmp_path, monkeypatch)
        with pytest.raises(App.Error, match=r"13\.55.*13\.68 or later"):
            App(["-b", str(tmp_path / "blank.RW2"), str(tmp_path / "neg1.RW2")]).run()
        assert not (tmp_path / "neg1_inv.tif").exists()

    def test_old_exiftool_unused_not_checked(self, tmp_path, captures, monkeypatch):
        log = self._old_exiftool(tmp_path, monkeypatch)
        assert _run(tmp_path, "--group-gap", "0", str(tmp_path / "neg1.RW2")) == 0
        assert not log.exists()

    def test_averages_a_burst(self, tmp_path, captures, synthetic, capsys):
        names = [f"b{i}.RW2" for i in range(4)]
        _burst(captures, synthetic, tmp_path, [(n, None) for n in names])
        assert _run(tmp_path, *[str(tmp_path / n) for n in names]) == 0
        assert (tmp_path / "b0_inv.tif").is_file()
        assert not (tmp_path / "b1_inv.tif").exists()
        assert "4 frames" in capsys.readouterr().out

    def test_separate_bursts(self, tmp_path, captures, synthetic):
        _burst(captures, synthetic, tmp_path, [("a0.RW2", None), ("a1.RW2", None)])
        _burst(captures, synthetic, tmp_path, [("c0.RW2", None), ("c1.RW2", None)], start=60)
        names = ["a0.RW2", "a1.RW2", "c0.RW2", "c1.RW2"]
        assert _run(tmp_path, *[str(tmp_path / n) for n in names]) == 0
        assert (tmp_path / "a0_inv.tif").is_file()
        assert (tmp_path / "c0_inv.tif").is_file()
        assert not (tmp_path / "a1_inv.tif").exists()

    def test_group_gap_zero_keeps_frames_apart(self, tmp_path, captures, synthetic):
        names = [f"b{i}.RW2" for i in range(3)]
        _burst(captures, synthetic, tmp_path, [(n, None) for n in names])
        args = ["--group-gap", "0", *[str(tmp_path / n) for n in names]]
        assert _run(tmp_path, *args) == 0
        for i in range(3):
            assert (tmp_path / f"b{i}_inv.tif").is_file()

    def test_group_size_ignores_gaps(self, tmp_path, captures, synthetic, capsys):
        _burst(captures, synthetic, tmp_path, [("a0.RW2", None), ("a1.RW2", None)], step=20)
        later = [("c0.RW2", None), ("c1.RW2", None)]
        _burst(captures, synthetic, tmp_path, later, start=50, step=20)
        names = ["c1.RW2", "a0.RW2", "c0.RW2", "a1.RW2"]
        assert _run(tmp_path, "--group-size", "2", *[str(tmp_path / n) for n in names]) == 0
        assert sorted(p.name for p in tmp_path.glob("*_inv.tif")) == ["a0_inv.tif", "c0_inv.tif"]
        assert capsys.readouterr().out.count("2 frames") == 2

    def test_group_size_must_divide_captures(self, tmp_path, captures, synthetic):
        names = [f"b{i}.RW2" for i in range(3)]
        _burst(captures, synthetic, tmp_path, [(n, None) for n in names])
        with pytest.raises(App.Error, match="3 captures"):
            _run(tmp_path, "--group-size", "2", *[str(tmp_path / n) for n in names])
        assert captures.loaded == []

    def test_negative_dir(self, tmp_path, captures, synthetic, capsys):
        names = [f"b{i}.RW2" for i in range(2)]
        _burst(captures, synthetic, tmp_path, [(n, None) for n in names])
        pos, neg = tmp_path / "pos", tmp_path / "neg"
        args = ["-o", str(pos), "--negative-dir", str(neg)]
        assert _run(tmp_path, *args, *[str(tmp_path / n) for n in names]) == 0
        assert (pos / "b0_inv.tif").is_file()
        data = tifffile.imread(neg / "b0_neg.tif")
        assert data.dtype == np.uint16
        want = (captures.files["b0.RW2"] + captures.files["b1.RW2"]) / 2
        assert np.abs(data / 65535.0 - want).max() < 0.02
        with tifffile.TiffFile(neg / "b0_neg.tif") as tif:
            icc = tif.pages[0].tags[34675].value
        assert b"camera RGB, linear" in icc
        assert "b0_neg.tif" in capsys.readouterr().out

    def test_reverse_mirrors_only_the_positive(self, tmp_path, captures):
        src = str(tmp_path / "neg1.RW2")
        for name, extra in (("a", []), ("b", ["--reverse"])):
            out = ["-o", str(tmp_path / name), "--negative-dir", str(tmp_path / f"{name}neg")]
            assert _run(tmp_path, *out, *extra, src) == 0
        plain, mirrored = (tifffile.imread(tmp_path / n / "neg1_inv.tif") for n in "ab")
        assert not np.array_equal(plain, mirrored)
        np.testing.assert_array_equal(mirrored, plain[:, ::-1])
        plain, same = (tifffile.imread(tmp_path / f"{n}neg" / "neg1_neg.tif") for n in "ab")
        np.testing.assert_array_equal(same, plain)

    def test_negative_dir_respects_overwrite(self, tmp_path, captures):
        neg = tmp_path / "neg"
        neg.mkdir()
        (neg / "neg1_neg.tif").write_bytes(b"old")
        assert _run(tmp_path, "--negative-dir", str(neg), str(tmp_path / "neg1.RW2")) == 0
        assert (neg / "neg1_neg.tif").read_bytes() == b"old"
        assert (tmp_path / "neg1_inv.tif").is_file()

    def test_negative_tiff_is_an_input(self, tmp_path, captures, capsys):
        neg = tmp_path / "neg"
        assert _run(tmp_path, "--negative-dir", str(neg), str(tmp_path / "neg1.RW2")) == 0
        first = tifffile.imread(tmp_path / "neg1_inv.tif")
        out = tmp_path / "again"
        args = ["--group-size", "8", "-o", str(out), str(neg / "neg1_neg.tif")]
        loaded = len(captures.loaded)
        assert _run(tmp_path, *args) == 0
        # only the blank is decoded; the negative comes from the TIFF
        assert len(captures.loaded) == loaded + 1
        again = tifffile.imread(out / "neg1_inv.tif")
        assert np.abs(again.astype(int) - first.astype(int)).max() < 200

    def test_white_from(self, tmp_path, captures, synthetic, capsys):
        neg = tmp_path / "neg"
        assert _run(tmp_path, "--negative-dir", str(neg), str(tmp_path / "neg1.RW2")) == 0
        capsys.readouterr()
        ref = neg / "neg1_neg.tif"
        args = ["--white-from", str(ref), "--white-from", str(ref), "-o", str(tmp_path / "wb")]
        assert _run(tmp_path, *args, str(tmp_path / "neg1.RW2")) == 0
        out = capsys.readouterr().out
        assert "white balance from 2 frames" in out
        assert (tmp_path / "wb" / "neg1_inv.tif").is_file()

    def test_black_at_base(self, tmp_path, captures, capsys):
        assert _run(tmp_path, "--black-at-base", str(tmp_path / "neg1.RW2")) == 0
        assert "black 0.000/0.000/0.000" in capsys.readouterr().out

    @staticmethod
    def _faint(synthetic) -> np.ndarray:
        fade = 10.0 ** (-0.02 * synthetic.scene)[..., None]
        return np.where(
            synthetic.holes[..., None], synthetic.blank, synthetic.blank * fade
        ).astype(np.float32)

    def _add(self, captures, tmp_path, name, img):
        captures.files[name] = img
        (tmp_path / name).write_bytes(b"raw")
        return str(tmp_path / name)

    def test_frame_without_picture_uses_run_white(
        self, tmp_path, captures, synthetic, capsys, caplog
    ):
        # the faint frame comes first, before any white point is known
        faint = self._add(captures, tmp_path, "a_faint.RW2", self._faint(synthetic))
        neg2 = self._add(captures, tmp_path, "neg2.RW2", synthetic.negative)
        caplog.set_level(logging.WARNING)
        assert _run(tmp_path, faint, str(tmp_path / "neg1.RW2"), neg2) == 0
        for name in ("a_faint", "neg1", "neg2"):
            assert (tmp_path / f"{name}_inv.tif").is_file()
        lines = capsys.readouterr().out.splitlines()
        white = [ln.split("white ")[1].split(",")[0] for ln in lines if "neg1_inv" in ln][0]
        faint_line = [ln for ln in lines if "a_faint_inv" in ln][0]
        assert "black 0.000/0.000/0.000" in faint_line
        assert f"white {white}" in faint_line
        assert "a_faint.RW2: no picture area found" in caplog.text
        assert "median white point of 2 other frames" in caplog.text

    def test_frame_without_picture_alone_fails(self, tmp_path, captures, synthetic, caplog):
        faint = self._add(captures, tmp_path, "a_faint.RW2", self._faint(synthetic))
        assert _run(tmp_path, faint) == 1
        assert not (tmp_path / "a_faint_inv.tif").exists()
        assert "no picture area found" in caplog.text

    def test_frame_without_picture_alone_uses_white_from(
        self, tmp_path, captures, synthetic, capsys, caplog
    ):
        neg = tmp_path / "neg"
        assert _run(tmp_path, "--negative-dir", str(neg), str(tmp_path / "neg1.RW2")) == 0
        out = capsys.readouterr().out
        white = out.split("white ")[1].split(",")[0]
        faint = self._add(captures, tmp_path, "a_faint.RW2", self._faint(synthetic))
        ref = str(neg / "neg1_neg.tif")
        caplog.set_level(logging.WARNING)
        assert _run(tmp_path, "--white-from", ref, faint) == 0
        line = [ln for ln in capsys.readouterr().out.splitlines() if "a_faint_inv" in ln][0]
        assert f"white {white}" in line
        assert "median white point of the 1 --white-from frame" in caplog.text

    def test_frame_without_picture_keeps_its_negative(self, tmp_path, captures, synthetic):
        faint = self._add(captures, tmp_path, "a_faint.RW2", self._faint(synthetic))
        neg = tmp_path / "neg"
        args = ["--negative-dir", str(neg), faint, str(tmp_path / "neg1.RW2")]
        assert _run(tmp_path, *args) == 0
        assert (neg / "a_faint_neg.tif").is_file()
        assert (tmp_path / "a_faint_inv.tif").is_file()

    def test_white_outliers(self):
        whites = [np.array([0.70, 1.0, 1.18]) * k for k in (0.9, 1.0, 1.1, 1.2)]
        whites.insert(2, np.array([0.84, 1.0, 0.80]))
        whites.append(np.array([0.73, 1.0, 1.07]))  # within the limit
        assert App._white_outliers(whites) == [2]
        assert App._white_outliers(whites[:2]) == []  # too few to judge

    def test_moved_frame_stops_the_run(self, tmp_path, captures, synthetic):
        moved = np.roll(synthetic.negative, 3, axis=0)
        frames = [("m0.RW2", None), ("m1.RW2", None), ("m2.RW2", moved), ("m3.RW2", moved)]
        _burst(captures, synthetic, tmp_path, frames)
        with pytest.raises(App.Error, match="m2.RW2.*moved"):
            _run(tmp_path, *[str(tmp_path / n) for n, _ in frames])
        assert not list(tmp_path.glob("*_inv.tif"))

    def test_max_shift_lets_moved_frame_in(self, tmp_path, captures, synthetic, capsys):
        moved = np.roll(synthetic.negative, 3, axis=0)
        frames = [("m0.RW2", None), ("m1.RW2", None), ("m2.RW2", moved), ("m3.RW2", moved)]
        _burst(captures, synthetic, tmp_path, frames)
        paths = [str(tmp_path / n) for n, _ in frames]
        assert _run(tmp_path, "--max-shift", "4", *paths) == 0
        assert "4 frames" in capsys.readouterr().out

    def test_moved_frame_error_names_max_shift(self, tmp_path, captures, synthetic):
        moved = np.roll(synthetic.negative, 3, axis=0)
        frames = [("m0.RW2", None), ("m1.RW2", moved)]
        _burst(captures, synthetic, tmp_path, frames)
        with pytest.raises(App.Error, match="--max-shift"):
            _run(tmp_path, *[str(tmp_path / n) for n, _ in frames])

    def test_registers_small_shift(self, tmp_path, captures, synthetic, capsys):
        moved = np.roll(synthetic.negative, 1, axis=0)
        frames = [("r0.RW2", None), ("r1.RW2", moved)]
        _burst(captures, synthetic, tmp_path, frames)
        assert _run(tmp_path, *[str(tmp_path / n) for n, _ in frames]) == 0
        assert "2 frames" in capsys.readouterr().out
        assert not (tmp_path / "r1_inv.tif").exists()

    def test_dry_run_shows_groups(self, tmp_path, captures, synthetic, capsys):
        names = [f"b{i}.RW2" for i in range(3)]
        _burst(captures, synthetic, tmp_path, [(n, None) for n in names])
        assert _run(tmp_path, "--dry-run", *[str(tmp_path / n) for n in names]) == 0
        out = capsys.readouterr().out
        assert "b0.RW2, b1.RW2, b2.RW2 ->" in out
        assert "b0_inv.tif" in out

    def test_grouping_needs_exiftool(self, tmp_path, captures, monkeypatch):
        def missing(self):
            raise ExifTool.Error("exiftool: not found")

        monkeypatch.setattr(ExifTool, "check", missing)
        with pytest.raises(App.Error, match="--group-gap 0"):
            _run(tmp_path, str(tmp_path / "neg1.RW2"))
        assert _run(tmp_path, "--group-gap", "0", str(tmp_path / "neg1.RW2")) == 0

    def test_checks_exiftool_before_work(self, tmp_path, captures, monkeypatch):
        def missing(self):
            raise ExifTool.Error("exiftool: not found")

        monkeypatch.setattr(ExifTool, "check", missing)
        with pytest.raises(App.Error, match="exiftool"):
            App(["-b", str(tmp_path / "blank.RW2"), str(tmp_path / "neg1.RW2")]).run()
        assert captures.loaded == []
