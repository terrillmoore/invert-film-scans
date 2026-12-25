##############################################################################
#
# Name: test_pixelshift.py
#
# Function:
#       Tests for PixelShift, and for finding and combining sets in App
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import logging
import pathlib

import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter

from invert_film_scans.app import App
from invert_film_scans.exiftool import ExifTool
from invert_film_scans.pixelshift import PixelShift
from invert_film_scans.rawloader import RawLoader
from invert_film_scans.stack import FrameStack

RGGB = np.array([[0, 1], [1, 2]])


def _scene(seed: int = 1, n: int = 400) -> np.ndarray:
    """A color picture with fine detail, blurred about as much as a lens would."""
    noise = np.random.default_rng(seed).standard_normal((n, n))
    detail = gaussian_filter(noise, 1.0, mode="wrap")
    luma = np.exp(0.1 * detail / detail.std())[..., None]
    return (luma * np.array([0.3, 0.4, 0.2])).astype(np.float32)


def _mosaic(img: np.ndarray, colors: np.ndarray = RGGB) -> np.ndarray:
    h, w, _ = img.shape
    rows, cols = np.mgrid[0:h, 0:w]
    return img[rows, cols, colors[rows % 2, cols % 2]]


def _shots(
    scene: np.ndarray,
    levels=(1.0, 1.0, 1.0, 1.0),
    drift=((0, 0), (0, 0), (0, 0), (0, 0)),
    colors: np.ndarray = RGGB,
) -> list[np.ndarray]:
    """The mosaics of a set: the picture moved by each step, then sampled."""
    out = []
    for (sy, sx), (dy, dx), level in zip(PixelShift.STEPS, drift, levels, strict=True):
        img = np.roll(scene, (sy, sx), axis=(0, 1))
        if dy or dx:
            img = FrameStack.fourier_shift(img, dy, dx)
        out.append(np.clip(_mosaic(img, colors) * level, 0, 1).astype(np.float32))
    return out


class _Loader:
    """Serves mosaics by path; load() is a crude demosaic."""

    def __init__(self, mosaics: dict[pathlib.Path, np.ndarray]) -> None:
        self.mosaics = mosaics
        self.demosaiced: list[pathlib.Path] = []

    def load_mosaic(self, path):
        return self.mosaics[path], RGGB

    def load(self, path):
        self.demosaiced.append(path)
        m = self.mosaics[path]
        mean = (np.roll(m, 1, 0) + np.roll(m, -1, 0) + np.roll(m, 1, 1) + np.roll(m, -1, 1)) / 4
        rows, cols = np.indices(m.shape)
        green = np.where((rows + cols) % 2 == 1, m, mean)
        return np.repeat(green[..., None], 3, axis=2).astype(np.float32)


PATHS = [pathlib.Path(f"{i}.ARW") for i in range(1, 5)]
INNER = (slice(1, None), slice(None, -1))  # without the repeated row and column


def _load(mosaics, **kwargs):
    loader = _Loader(dict(zip(PATHS, mosaics, strict=True)))
    return PixelShift(loader, **kwargs).load(PATHS), loader


class TestCombine:
    @pytest.mark.parametrize("pattern", [RGGB, RGGB[::-1], RGGB[:, ::-1], RGGB[::-1, ::-1]])
    def test_recovers_every_pixel(self, pattern):
        scene = _scene(n=64)
        out = PixelShift.combine(_shots(scene, colors=pattern), pattern, [1.0] * 4)
        np.testing.assert_allclose(out[INNER], scene[INNER], rtol=1e-6)

    def test_border_repeats_neighbors(self):
        out = PixelShift.combine(_shots(_scene(n=64)), RGGB, [1.0] * 4)
        np.testing.assert_array_equal(out[0], out[1])
        np.testing.assert_array_equal(out[:, -1], out[:, -2])

    def test_uneven_exposure_leaves_no_pattern(self):
        flat = np.broadcast_to(np.float32([0.3, 0.4, 0.2]), (64, 64, 3))
        result, _ = _load_flat(_shots(flat, levels=(1.0, 1.01, 1.09, 0.98)))
        assert result.levels == pytest.approx([1.0, 1.01, 1.09, 0.98], abs=1e-5)
        spread = np.ptp(result.image, axis=(0, 1)) / result.image[5, 5]
        assert spread.max() < 1e-5
        assert result.image[5, 5] == pytest.approx(1.02 * flat[0, 0], rel=1e-5)

    def test_clipped_area_stays_clipped(self):
        scene = np.full((64, 64, 3), 0.3, np.float32)
        scene[20:40, 20:40] = 1.5
        result, _ = _load_flat(_shots(scene, levels=(1.0, 1.0, 1.1, 1.0)))
        assert (result.image[22:38, 22:38] == 1.0).all()


def _load_flat(mosaics):
    """Combine shots with no detail to measure movement by, like a blank."""
    loader = _Loader(dict(zip(PATHS, mosaics, strict=True)))
    return PixelShift(loader).load(PATHS, check_movement=False), loader


class TestLoad:
    def test_still_set_is_combined(self):
        scene = _scene()
        result, loader = _load(_shots(scene))
        assert not result.averaged
        assert result.moved < 0.1
        assert loader.demosaiced == []
        np.testing.assert_allclose(result.image[INNER], scene[INNER], rtol=1e-3)

    def test_moved_set_is_averaged(self):
        drift = ((0, 0), (0, 0), (0, 0), (0.6, -0.5))
        result, loader = _load(_shots(_scene(), drift=drift))
        assert result.averaged
        assert result.moved == pytest.approx(0.6, abs=0.1)
        assert loader.demosaiced == PATHS

    def test_all_sharp_shots_are_averaged(self):
        drift = ((0, 0), (0, 0), (0, 0), (0.6, -0.5))
        result, _ = _load(_shots(_scene(), drift=drift))
        assert result.left_out == []

    @pytest.mark.parametrize("blurred", [0, 1, 3])
    def test_blurred_shot_is_left_out_of_the_average(self, blurred):
        scene = _scene()
        shots = _shots(scene)
        drift = [(0, 0)] * 4
        drift[blurred] = (0.6, 0)
        soft = gaussian_filter(scene, (2, 2, 0), mode="wrap")
        shots[blurred] = _shots(soft, drift=drift)[blurred]
        result, loader = _load(shots)
        assert result.averaged
        assert result.left_out == [blurred + 1]
        kept = [i for i in range(4) if i != blurred]
        assert loader.demosaiced == [PATHS[i] for i in kept]
        # as sharp as the shots that were kept
        clean = _Loader(dict(zip(PATHS, _shots(scene), strict=True))).load(PATHS[kept[0]])
        inner = (slice(8, -8), slice(8, -8), 1)
        assert result.image[inner].std() == pytest.approx(clean[inner].std(), rel=0.03)

    def test_blurred_shot_that_moved_far_is_no_error(self):
        scene = _scene()
        shots = _shots(scene)
        drift = ((0, 0), (0, 0), (0, 0), (4.0, 0))
        soft = gaussian_filter(scene, (2, 2, 0), mode="wrap")
        shots[3] = _shots(soft, drift=drift)[3]
        result, _ = _load(shots)
        assert result.left_out == [4]

    def test_step_does_not_count_against_the_limit(self):
        # shot 3 is 1.6 px from the first, but only 0.6 px of that is movement
        drift = ((0, 0), (0, 0), (-0.6, 0), (0, 0))
        result, _ = _load(_shots(_scene(), drift=drift), max_shift=1.0)
        assert result.averaged

    def test_too_much_movement_is_an_error(self):
        drift = ((0, 0), (0, 0), (0, 0), (4.0, 0))
        with pytest.raises(PixelShift.Error, match=r"4\.ARW: moved"):
            _load(_shots(_scene(), drift=drift))

    def test_other_picture_is_an_error(self):
        shots = _shots(_scene())
        shots[2] = _shots(_scene(seed=2))[2]
        with pytest.raises(PixelShift.Error, match=r"3\.ARW: doesn't match"):
            _load(shots)

    def test_bad_exposure_is_an_error(self):
        with pytest.raises(PixelShift.Error, match="exposures differ"):
            _load(_shots(_scene(), levels=(0.15, 1.0, 1.0, 1.0)))

    def test_dark_set_is_an_error(self):
        with pytest.raises(PixelShift.Error, match=r"1\.ARW: no area"):
            _load([np.zeros((64, 64), np.float32)] * 4)

    def test_needs_four_shots(self):
        with pytest.raises(PixelShift.Error, match="3 shots; need 4"):
            PixelShift(_Loader({})).load(PATHS[:3])


class _FakeRaw:
    """A 4 x 4 mosaic with a black level of 512 and white of 16383."""

    raw_pattern = np.array([[0, 1], [3, 2]])
    color_desc = b"RGBG"
    black_level_per_channel = [512, 512, 512, 512]
    white_level = 16383
    raw_colors_visible = np.tile(raw_pattern, (2, 2))

    def __init__(self, data):
        self.raw_image_visible = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestLoadMosaic:
    def test_scales_to_white(self, monkeypatch, tmp_path):
        data = np.full((4, 4), 512, np.uint16)
        data[0, 0], data[0, 1] = 16383, 500
        monkeypatch.setattr(
            "invert_film_scans.rawloader.rawpy.imread", lambda p: _FakeRaw(data)
        )
        path = tmp_path / "x.ARW"
        path.write_bytes(b"")
        mosaic, colors = RawLoader().load_mosaic(path)
        assert mosaic.dtype == np.float32
        assert (mosaic[0, 0], mosaic[0, 1], mosaic[1, 1]) == (1.0, 0.0, 0.0)
        np.testing.assert_array_equal(colors, RGGB)

    def test_other_pattern_is_an_error(self, monkeypatch, tmp_path):
        fake = _FakeRaw(np.zeros((6, 6), np.uint16))
        fake.raw_pattern = np.zeros((6, 6), int)
        monkeypatch.setattr("invert_film_scans.rawloader.rawpy.imread", lambda p: fake)
        path = tmp_path / "x.RAF"
        path.write_bytes(b"")
        with pytest.raises(RawLoader.Error, match="color pattern"):
            RawLoader().load_mosaic(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(RawLoader.Error, match="not found"):
            RawLoader().load_mosaic(tmp_path / "no.ARW")


class TestPixelShiftShots:
    def test_reads_places(self, tmp_path):
        prog = tmp_path / "fake-exiftool"
        prog.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "-ver" ]; then echo 13.68; exit; fi\n'
            "cat <<'END'\n"
            '[{"SourceFile": "a.ARW", "PixelShiftInfo": "Group 05221203, Shot 2/4 (0x2d7)"},\n'
            ' {"SourceFile": "b.ARW", "PixelShiftInfo": "n/a"},\n'
            ' {"SourceFile": "c.ARW"}]\n'
            "END\n"
        )
        prog.chmod(0o755)
        a, b, c = (pathlib.Path(n) for n in ("a.ARW", "b.ARW", "c.ARW"))
        places = ExifTool(program=str(prog)).pixel_shift_shots([a, b, c])
        assert places == {a: ExifTool.Shot("05221203 0x2d7", 2, 4)}


@pytest.fixture
def sets(monkeypatch, synthetic, tmp_path):
    """A blank set (b1-b4), a negative set (n1-n4) and an ordinary capture."""
    files, places = {}, {}
    grain = 1 + 0.02 * np.random.default_rng(5).standard_normal(synthetic.negative.shape[:2])
    pictures = {"b": synthetic.blank, "n": synthetic.negative * grain[..., None]}
    for name, img in pictures.items():
        for i, mosaic in enumerate(_shots(img.astype(np.float32)), 1):
            path = tmp_path / f"{name}{i}.ARW"
            path.write_bytes(b"raw")
            files[path.name] = mosaic
            places[path.name] = ExifTool.Shot(name, i, 4)
    (tmp_path / "single.ARW").write_bytes(b"raw")
    files["single.ARW"] = synthetic.negative

    def load_mosaic(self, path):
        return files[path.name], RGGB

    def load(self, path):
        if files[path.name].ndim == 2:
            return _Loader({path: files[path.name]}).load(path)
        return files[path.name]

    monkeypatch.setattr(RawLoader, "load_mosaic", load_mosaic)
    monkeypatch.setattr(RawLoader, "load", load)
    monkeypatch.setattr(ExifTool, "check", lambda self: "exiftool")
    monkeypatch.setattr(ExifTool, "capture_times", lambda self, paths: dict.fromkeys(paths))
    monkeypatch.setattr(
        ExifTool,
        "pixel_shift_shots",
        lambda self, paths: {p: places[p.name] for p in paths if p.name in places},
    )
    return places


def _run(tmp_path, names, *extra: str, blank: str = "b1.ARW") -> int:
    paths = [str(tmp_path / n) for n in names]
    out = ["-o", str(tmp_path / "pos"), "--skip-metadata"]
    return App(["-b", str(tmp_path / blank), *out, *extra, *paths]).run()


NEG = ["n1.ARW", "n2.ARW", "n3.ARW", "n4.ARW"]
BLANK = ["b1.ARW", "b2.ARW", "b3.ARW", "b4.ARW"]


class TestRun:
    def test_combines_sets(self, tmp_path, sets, capsys):
        assert _run(tmp_path, [*BLANK, *reversed(NEG), "single.ARW"]) == 0
        assert sorted(p.name for p in (tmp_path / "pos").iterdir()) == [
            "n1_inv.tif",
            "single_inv.tif",
        ]
        out = capsys.readouterr().out
        assert "n1.ARW (4 shots)" in out
        assert tifffile.imread(tmp_path / "pos" / "n1_inv.tif").shape == (240, 320, 3)

    @pytest.mark.parametrize("blank", ["b1.ARW", "b3.ARW"])
    def test_blank_set_is_found_beside_it(self, tmp_path, sets, blank):
        assert _run(tmp_path, NEG, blank=blank) == 0

    def test_incomplete_blank_set(self, tmp_path, sets):
        (tmp_path / "b2.ARW").unlink()
        with pytest.raises(App.Error, match="b1.ARW: incomplete"):
            _run(tmp_path, NEG)

    def test_incomplete_set(self, tmp_path, sets):
        with pytest.raises(App.Error, match="incomplete pixel-shift set.*found 1, 2, 4"):
            _run(tmp_path, ["n1.ARW", "n2.ARW", "n4.ARW"])

    def test_sixteen_shots(self, tmp_path, sets):
        for i in range(1, 5):
            sets[f"n{i}.ARW"] = ExifTool.Shot("n", i, 16)
        with pytest.raises(App.Error, match="set of 16 shots"):
            _run(tmp_path, NEG)

    def test_dry_run_lists_shots(self, tmp_path, sets, capsys):
        assert _run(tmp_path, NEG, "--dry-run") == 0
        assert "n1.ARW, n2.ARW, n3.ARW, n4.ARW -> " in capsys.readouterr().out

    def test_ignore_pixel_shift(self, tmp_path, sets, capsys):
        assert _run(tmp_path, NEG, "--ignore-pixel-shift", "--dry-run") == 0
        assert capsys.readouterr().out.count(" -> ") == 4

    def test_other_raw_files_need_no_exiftool(self, tmp_path, sets, monkeypatch):
        def fail(self, paths):
            raise AssertionError("not needed")

        monkeypatch.setattr(ExifTool, "pixel_shift_shots", fail)
        for name in ("b.RW2", "n.RW2"):
            (tmp_path / name).write_bytes(b"raw")
        assert _run(tmp_path, ["n.RW2"], "--dry-run", blank="b.RW2") == 0

    def test_warns_when_averaged(self, tmp_path, sets, monkeypatch, caplog):
        moved = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.4, 0.0)]
        monkeypatch.setattr(PixelShift, "residuals", lambda self, *args: moved)
        with caplog.at_level(logging.WARNING):
            _run(tmp_path, NEG)
        assert "averaged the shots in place of combining them" in caplog.text
        assert "left out" not in caplog.text

    def test_warning_names_the_shot_left_out(self, tmp_path, sets, monkeypatch, caplog):
        moved = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.4, 0.0)]
        monkeypatch.setattr(PixelShift, "residuals", lambda self, *args: moved)
        monkeypatch.setattr(PixelShift, "detail", lambda self, *args: [1.0, 1.0, 0.9, 0.3])
        with caplog.at_level(logging.WARNING):
            _run(tmp_path, NEG)
        assert "left out shot 4, which is blurred" in caplog.text

    def test_bad_set_is_reported_and_the_run_goes_on(self, tmp_path, sets, monkeypatch, caplog):
        def load(self, paths, *, check_movement=True):
            if check_movement:
                raise PixelShift.Error(f"{paths[0]}: exposures differ")
            return real(self, paths, check_movement=False)

        real = PixelShift.load
        monkeypatch.setattr(PixelShift, "load", load)
        assert _run(tmp_path, [*NEG, "single.ARW"]) == 1
        assert "exposures differ" in caplog.text
        assert (tmp_path / "pos" / "single_inv.tif").exists()
