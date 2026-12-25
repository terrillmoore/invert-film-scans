##############################################################################
#
# Name: test_io.py
#
# Function:
#       Tests for RawLoader, TiffWriter and ExifTool
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import io
import pathlib
import shutil
import subprocess

import numpy as np
import pytest
import tifffile
from PIL import ImageCms

from invert_film_scans.exiftool import ExifTool
from invert_film_scans.icc import IccProfile
from invert_film_scans.rawloader import RawLoader
from invert_film_scans.tiffwriter import TiffWriter


class _FakeRaw:
    """Stands in for a rawpy.RawPy object."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = data
        self.kwargs: dict = {}
        self.rgb_xyz_matrix = np.array(
            [
                [0.7771, -0.302, -0.0629],
                [-0.4029, 1.195, 0.2345],
                [-0.0821, 0.1977, 0.6119],
                [0, 0, 0],
            ]
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def postprocess(self, **kwargs):
        self.kwargs = kwargs
        return self.data


class TestRawLoader:
    def test_decodes_linear_camera_rgb(self, monkeypatch, tmp_path):
        data = np.array([[[0, 32768, 65535]]], np.uint16)
        fake = _FakeRaw(data)
        monkeypatch.setattr("invert_film_scans.rawloader.rawpy.imread", lambda p: fake)
        path = tmp_path / "x.RW2"
        path.write_bytes(b"")
        img = RawLoader().load(path)
        assert img.dtype == np.float32
        assert img[0, 0] == pytest.approx([0.0, 0.5, 1.0], abs=1e-4)
        import rawpy

        k = fake.kwargs
        assert k["gamma"] == (1, 1)
        assert k["no_auto_bright"] is True
        assert k["output_bps"] == 16
        assert k["user_wb"] == [1, 1, 1, 1]
        assert k["output_color"] == rawpy.ColorSpace.raw
        assert k["user_flip"] == 0
        assert k["adjust_maximum_thr"] == 0.0

    def test_reads_camera_matrix(self, monkeypatch, tmp_path):
        fake = _FakeRaw(np.zeros((1, 1, 3), np.uint16))
        monkeypatch.setattr("invert_film_scans.rawloader.rawpy.imread", lambda p: fake)
        path = tmp_path / "x.RW2"
        path.write_bytes(b"")
        m = RawLoader().xyz_to_camera(path)
        assert m.shape == (3, 3)
        assert m[0] == pytest.approx([0.7771, -0.302, -0.0629])

    def test_reports_unreadable_file(self, tmp_path):
        bad = tmp_path / "bad.RW2"
        bad.write_bytes(b"not a raw file")
        with pytest.raises(RawLoader.Error, match="bad.RW2"):
            RawLoader().load(bad)

    def test_reports_missing_file(self, tmp_path):
        with pytest.raises(RawLoader.Error, match="missing.RW2"):
            RawLoader().load(tmp_path / "missing.RW2")


class TestTiffWriter:
    def test_writes_16_bit_with_profile(self, tmp_path):
        img = np.linspace(0, 1, 4 * 5 * 3, dtype=np.float32).reshape(4, 5, 3)
        icc = IccProfile.adobe_rgb_compatible().to_bytes()
        out = tmp_path / "a.tif"
        TiffWriter(icc).write(out, img)
        with tifffile.TiffFile(out) as t:
            page = t.pages[0]
            data = page.asarray()
            assert data.dtype == np.uint16
            assert data.shape == (4, 5, 3)
            assert bytes(page.tags[34675].value) == icc
        assert data[0, 0, 0] == 0
        assert data[-1, -1, -1] == 65535
        assert np.abs(data / 65535 - img).max() < 1e-4

    def test_clips_out_of_range(self, tmp_path):
        img = np.array([[[-0.5, 0.5, 1.5]]], np.float32)
        out = tmp_path / "b.tif"
        TiffWriter(IccProfile.adobe_rgb_compatible().to_bytes()).write(out, img)
        assert tifffile.imread(out)[0, 0].tolist() == [0, 32768, 65535]

    def test_profile_readable(self, tmp_path):
        icc = IccProfile.adobe_rgb_compatible().to_bytes()
        out = tmp_path / "c.tif"
        TiffWriter(icc).write(out, np.zeros((2, 2, 3), np.float32))
        with tifffile.TiffFile(out) as t:
            prof = ImageCms.ImageCmsProfile(io.BytesIO(bytes(t.pages[0].tags[34675].value)))
        assert "Adobe RGB" in ImageCms.getProfileDescription(prof)


needs_exiftool = pytest.mark.skipif(shutil.which("exiftool") is None, reason="needs exiftool")


class TestExifTool:
    @needs_exiftool
    def test_copies_camera_tags_and_keeps_profile(self, tmp_path):
        icc = IccProfile.adobe_rgb_compatible().to_bytes()
        writer = TiffWriter(icc)
        src = tmp_path / "src.tif"
        dst = tmp_path / "dst.tif"
        tifffile.imwrite(src, np.zeros((2, 2, 3), np.uint16), photometric="rgb")
        subprocess.run(
            [
                "exiftool", "-q", "-overwrite_original",
                "-Make=Panasonic", "-Model=DMC-GX85",
                "-DateTimeOriginal=2026:11:04 02:23:00", str(src),
            ],
            check=True,
        )  # fmt: skip
        writer.write(dst, np.zeros((2, 2, 3), np.float32))
        ExifTool().copy_metadata(src, dst)
        out = subprocess.run(
            ["exiftool", "-s3", "-Make", "-Model", "-DateTimeOriginal", str(dst)],
            capture_output=True, text=True, check=True,
        ).stdout.split("\n")  # fmt: skip
        assert out[:3] == ["Panasonic", "DMC-GX85", "2026:11:04 02:23:00"]
        with tifffile.TiffFile(dst) as t:
            assert bytes(t.pages[0].tags[34675].value) == icc

    @needs_exiftool
    def test_leaves_out_the_camera_owner(self, tmp_path):
        src, dst = tmp_path / "src.tif", tmp_path / "dst.tif"
        for p in (src, dst):
            tifffile.imwrite(p, np.zeros((2, 2, 3), np.uint16), photometric="rgb")
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original", "-EXIF:Artist=A. Lender",
             "-EXIF:Copyright=A. Lender", "-EXIF:OwnerName=A. Lender", "-Model=X", str(src)],
            check=True,
        )  # fmt: skip
        ExifTool().copy_metadata(src, dst)
        out = subprocess.run(
            ["exiftool", "-a", "-s", str(dst)], capture_output=True, text=True, check=True
        ).stdout
        assert "Model" in out
        assert "Lender" not in out

    @needs_exiftool
    def test_reads_capture_times(self, tmp_path):
        import datetime as dt

        a = tmp_path / "a.tif"
        b = tmp_path / "b.tif"
        c = tmp_path / "c.tif"
        for p in (a, b, c):
            tifffile.imwrite(p, np.zeros((2, 2, 3), np.uint16), photometric="rgb")
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original",
             "-DateTimeOriginal=2026:11:16 11:05:16", "-SubSecTimeOriginal=240", str(a)],
            check=True,
        )  # fmt: skip
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original",
             "-DateTimeOriginal=2026:11:16 11:05:17", str(b)],
            check=True,
        )  # fmt: skip
        times = ExifTool().capture_times([a, b, c])
        assert times[a] == dt.datetime(2026, 11, 16, 11, 5, 16, 240000)
        assert times[b] == dt.datetime(2026, 11, 16, 11, 5, 17)
        assert times[c] is None

    @needs_exiftool
    def test_reports_failure(self, tmp_path):
        with pytest.raises(ExifTool.Error):
            ExifTool().copy_metadata(tmp_path / "nope.RW2", tmp_path / "nope.tif")

    def test_missing_program(self):
        with pytest.raises(ExifTool.Error, match="not found"):
            ExifTool(program="no-such-exiftool-program").check()

    @staticmethod
    def _stand_in(tmp_path, version: str) -> pathlib.Path:
        """A program that prints version for -ver and logs each run."""
        prog = tmp_path / "fake-exiftool"
        log = tmp_path / "runs.log"
        prog.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\necho "{version}"\n')
        prog.chmod(0o755)
        return prog

    @staticmethod
    def _runs(tmp_path) -> list[str]:
        log = tmp_path / "runs.log"
        return log.read_text().splitlines() if log.exists() else []

    def test_old_version_refused(self, tmp_path):
        prog = self._stand_in(tmp_path, "13.55")
        with pytest.raises(ExifTool.Error, match=r"13\.55.*13\.68 or later"):
            ExifTool(program=str(prog)).check()

    @pytest.mark.parametrize("version", ["13.68", "13.70", "14.00", "13.68\n"])
    def test_new_version_accepted(self, tmp_path, version):
        prog = self._stand_in(tmp_path, version)
        assert ExifTool(program=str(prog)).check() == str(prog)

    def test_unreadable_version_refused(self, tmp_path):
        prog = self._stand_in(tmp_path, "hello")
        with pytest.raises(ExifTool.Error, match="version"):
            ExifTool(program=str(prog)).check()

    def test_version_checked_once(self, tmp_path):
        prog = self._stand_in(tmp_path, "13.68")
        tool = ExifTool(program=str(prog))
        tool.check()
        tool.check()
        assert self._runs(tmp_path) == ["-ver"]

    def test_failed_check_remembered(self, tmp_path):
        prog = self._stand_in(tmp_path, "13.55")
        tool = ExifTool(program=str(prog))
        for _ in range(2):
            with pytest.raises(ExifTool.Error):
                tool.check()
        assert self._runs(tmp_path) == ["-ver"]

    def test_capture_times_checks_version(self, tmp_path):
        prog = self._stand_in(tmp_path, "13.55")
        with pytest.raises(ExifTool.Error, match="13.55"):
            ExifTool(program=str(prog)).capture_times([tmp_path / "a.RW2"])
        assert self._runs(tmp_path) == ["-ver"]

    def test_copy_metadata_checks_version(self, tmp_path):
        prog = self._stand_in(tmp_path, "13.55")
        with pytest.raises(ExifTool.Error, match="13.55"):
            ExifTool(program=str(prog)).copy_metadata(
                tmp_path / "a.RW2", tmp_path / "a.tif"
            )
        assert self._runs(tmp_path) == ["-ver"]

    def test_old_version_error_names_override(self, tmp_path, monkeypatch):
        monkeypatch.delenv(ExifTool.OK_VARIABLE, raising=False)
        prog = self._stand_in(tmp_path, "13.50")
        with pytest.raises(ExifTool.Error, match=f"{ExifTool.OK_VARIABLE}=13.50"):
            ExifTool(program=str(prog)).check()

    @pytest.mark.parametrize("value", ["13.50", " 13.50 ", "13.5"])
    def test_override_accepts_named_version(self, tmp_path, monkeypatch, caplog, value):
        monkeypatch.setenv(ExifTool.OK_VARIABLE, value)
        prog = self._stand_in(tmp_path, "13.50")
        assert ExifTool(program=str(prog)).check() == str(prog)
        assert "13.50" in caplog.text
        assert ExifTool.OK_VARIABLE in caplog.text

    @pytest.mark.parametrize("value", ["13.55", "", "yes", "13.68"])
    def test_override_refuses_other_versions(self, tmp_path, monkeypatch, value):
        monkeypatch.setenv(ExifTool.OK_VARIABLE, value)
        prog = self._stand_in(tmp_path, "13.50")
        with pytest.raises(ExifTool.Error, match="13.68 or later"):
            ExifTool(program=str(prog)).check()

    def test_override_not_needed_for_new_version(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setenv(ExifTool.OK_VARIABLE, "13.50")
        prog = self._stand_in(tmp_path, "13.68")
        assert ExifTool(program=str(prog)).check() == str(prog)
        assert caplog.text == ""

    def test_no_run_without_use(self, tmp_path):
        prog = self._stand_in(tmp_path, "13.55")
        ExifTool(program=str(prog))
        assert self._runs(tmp_path) == []
