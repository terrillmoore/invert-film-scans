##############################################################################
#
# Name: test_icc.py
#
# Function:
#       Tests for the IccProfile class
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
import shutil
import struct

import pytest
from PIL import Image, ImageCms

from invert_film_scans.icc import IccProfile


class TestIccProfile:
    def _tags(self, data: bytes) -> dict[bytes, bytes]:
        count = struct.unpack(">I", data[128:132])[0]
        tags = {}
        for i in range(count):
            sig, off, length = struct.unpack(">4sII", data[132 + 12 * i : 144 + 12 * i])
            tags[sig] = data[off : off + length]
        return tags

    def test_header_size_matches_length(self):
        data = IccProfile.adobe_rgb_compatible().to_bytes()
        assert struct.unpack(">I", data[:4])[0] == len(data)
        assert data[36:40] == b"acsp"
        assert data[12:16] == b"mntr"

    def test_lcms_accepts_profile_and_reads_description(self):
        data = IccProfile.adobe_rgb_compatible().to_bytes()
        prof = ImageCms.ImageCmsProfile(io.BytesIO(data))
        assert "Adobe RGB (1998)" in ImageCms.getProfileDescription(prof)

    def test_gamma_is_563_over_256(self):
        tags = self._tags(IccProfile.adobe_rgb_compatible().to_bytes())
        for sig in (b"rTRC", b"gTRC", b"bTRC"):
            assert tags[sig][:4] == b"curv"
            assert tags[sig][8:14] == b"\x00\x00\x00\x01\x02\x33"

    def test_gray_maps_to_gray_in_srgb(self):
        data = IccProfile.adobe_rgb_compatible().to_bytes()
        src = ImageCms.ImageCmsProfile(io.BytesIO(data))
        dst = ImageCms.createProfile("sRGB")
        xform = ImageCms.buildTransform(src, dst, "RGB", "RGB")
        for v in (32, 128, 220):
            r, g, b = ImageCms.applyTransform(Image.new("RGB", (1, 1), (v, v, v)), xform).getpixel(
                (0, 0)
            )
            assert max(r, g, b) - min(r, g, b) <= 1
            # Adobe RGB and sRGB tone curves are close: within a few counts
            assert abs(g - v) <= 6

    def test_primaries_match_adobe_rgb(self):
        tags = self._tags(IccProfile.adobe_rgb_compatible().to_bytes())

        def xyz(sig: bytes) -> list[float]:
            return [v / 65536 for v in struct.unpack(">3i", tags[sig][8:20])]

        assert [round(v, 3) for v in xyz(b"rXYZ")] == [0.610, 0.311, 0.019]
        assert [round(v, 3) for v in xyz(b"gXYZ")] == [0.205, 0.626, 0.061]
        assert [round(v, 3) for v in xyz(b"bXYZ")] == [0.149, 0.063, 0.745]
        assert [round(v, 3) for v in xyz(b"wtpt")] == [0.950, 1.000, 1.089]

    # Adobe RGB (1998), linear RGB to XYZ, D65
    ADOBE_D65 = [[0.5767, 0.1856, 0.1882], [0.2974, 0.6273, 0.0753], [0.0270, 0.0707, 0.9911]]

    # Camera RGB to XYZ (D50) of a Panasonic body, as written in a 2026-12-20
    # averaged negative. The columns sum to (2.03, 1.27, 1.21), far from D50.
    CAMERA_D50 = [[1.6666, 0.4568, -0.0913], [0.5657, 1.0923, -0.3902], [0.0253, -0.2109, 1.3947]]

    def _camera_xyz_to_camera(self):
        import numpy as np

        b = IccProfile.BRADFORD
        to_d65 = np.linalg.inv(b) @ np.diag((b @ IccProfile.D65) / (b @ IccProfile.D50)) @ b
        return np.linalg.inv(to_d65 @ np.array(self.CAMERA_D50))

    def _a2b0(self, data: bytes):
        """Decode the A2B0 lut16 tag: (grid points, matrix, CLUT as grid^3 x 3 XYZ)."""
        import numpy as np

        t = self._tags(data)[b"A2B0"]
        assert t[:4] == b"mft2"
        n_in, n_out, grid = t[8], t[9], t[10]
        assert (n_in, n_out) == (3, 3)
        matrix = [v / 65536 for v in struct.unpack(">9i", t[12:48])]
        in_entries, out_entries = struct.unpack(">HH", t[48:52])
        start = 52 + 2 * 3 * in_entries
        in_tables = np.frombuffer(t[52:start], ">u2").reshape(3, in_entries)
        n = grid**3 * 3
        clut = np.frombuffer(t[start : start + 2 * n], ">u2").reshape(grid, grid, grid, 3) / 32768
        out_tables = np.frombuffer(t[start + 2 * n :], ">u2").reshape(3, out_entries)
        for tab in (in_tables, out_tables):
            assert (tab == np.linspace(0, 65535, tab.shape[1]).round()).all()  # linear
        return grid, matrix, clut

    def test_camera_profile_is_input_class_with_a2b0_only(self):
        data = IccProfile.linear_camera(self._camera_xyz_to_camera()).to_bytes()
        assert struct.unpack(">I", data[:4])[0] == len(data)
        assert data[8:12] == b"\x02\x10\x00\x00"
        assert data[12:24] == b"scnrRGB XYZ "
        assert data[36:40] == b"acsp"
        assert set(self._tags(data)) == {b"desc", b"cprt", b"wtpt", b"A2B0"}

    def test_camera_profile_table_holds_bradford_adapted_matrix(self):
        import numpy as np

        data = IccProfile.linear_camera(np.linalg.inv(np.array(self.ADOBE_D65))).to_bytes()
        grid, matrix, clut = self._a2b0(data)
        assert matrix == [1, 0, 0, 0, 1, 0, 0, 0, 1]
        top = grid - 1
        # Bradford D65 -> D50 gives the published Adobe RGB colorants
        assert clut[top, 0, 0] == pytest.approx([0.6097, 0.3111, 0.0195], abs=2e-3)
        assert clut[0, top, 0] == pytest.approx([0.2053, 0.6257, 0.0609], abs=2e-3)
        assert clut[0, 0, top] == pytest.approx([0.1492, 0.0632, 0.7446], abs=2e-3)
        assert clut[0, 0, 0] == pytest.approx([0, 0, 0])
        # and every grid point is the same matrix applied to that point
        g = np.linspace(0, 1, grid)
        rgb = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1)
        assert clut == pytest.approx(rgb @ clut[[top, 0, 0], [0, top, 0], [0, 0, top]], abs=1e-4)

    def test_camera_profile_scales_brightest_channel_of_white_to_one(self):
        import numpy as np

        # a camera twice as sensitive: D65 white reads 2.0 before scaling
        xyz_to_camera = 2 * np.linalg.inv(np.array(self.ADOBE_D65))
        grid, _, clut = self._a2b0(IccProfile.linear_camera(xyz_to_camera).to_bytes())
        assert clut[0, grid - 1, 0] == pytest.approx([0.2053, 0.6257, 0.0609], abs=2e-3)

    def test_camera_profile_clips_table_to_lut16_range(self):
        import numpy as np

        _, _, clut = self._a2b0(IccProfile.linear_camera(self._camera_xyz_to_camera()).to_bytes())
        # camera (1, 1, 1) is X = 2.03, beyond the lut16 range; blue alone has X < 0
        assert clut[-1, -1, -1, 0] == pytest.approx(65535 / 32768)
        assert clut[0, 0, -1, 0] == 0
        # where the data lies, the table is the matrix
        assert clut[1, 2, 1] == pytest.approx(
            np.array(self.CAMERA_D50) @ (np.array([1, 2, 1]) / (len(clut) - 1)), abs=1e-4
        )

    def test_camera_profile_accepted_by_lcms(self):
        import numpy as np

        data = IccProfile.linear_camera(np.linalg.inv(np.array(self.ADOBE_D65))).to_bytes()
        prof = ImageCms.ImageCmsProfile(io.BytesIO(data))
        assert "camera" in ImageCms.getProfileDescription(prof)

    def test_camera_profile_d65_white_is_neutral_in_lcms(self):
        import numpy as np

        # with Adobe RGB as the "camera", camera (v, v, v) is D65 white
        data = IccProfile.linear_camera(np.linalg.inv(np.array(self.ADOBE_D65))).to_bytes()
        src = ImageCms.ImageCmsProfile(io.BytesIO(data))
        xform = ImageCms.buildTransform(src, ImageCms.createProfile("sRGB"), "RGB", "RGB")
        for v in (16, 64, 128):
            px = ImageCms.applyTransform(Image.new("RGB", (1, 1), (v, v, v)), xform).getpixel(
                (0, 0)
            )
            assert max(px) - min(px) <= 2

    @pytest.mark.skipif(shutil.which("sips") is None, reason="needs macOS sips (ColorSync)")
    def test_camera_profile_colorsync_matches_matrix(self, tmp_path):
        import subprocess

        import numpy as np
        import tifffile

        data = IccProfile.linear_camera(self._camera_xyz_to_camera()).to_bytes()
        cam = np.array([0.0251, 0.0652, 0.0452])  # mid-tone of a b&w negative
        tif = tmp_path / "neg.tif"
        tifffile.imwrite(
            tif,
            np.tile((cam * 65535).round().astype(np.uint16), (8, 8, 1)),
            photometric="rgb",
            extratags=[(34675, 7, len(data), data, True)],
        )
        png = tmp_path / "neg.png"
        subprocess.run(
            ["sips", "-m", "/System/Library/ColorSync/Profiles/sRGB Profile.icc",
             "-s", "format", "png", str(tif), "--out", str(png)],
            check=True, capture_output=True,
        )  # fmt: skip
        got = np.asarray(Image.open(png).convert("RGB"))[4, 4].astype(float)
        # XYZ (D50) to linear sRGB, Bradford-adapted
        x2s = np.array(
            [[3.1338561, -1.6168667, -0.4906146], [-0.9787684, 1.9161415, 0.0334540],
             [0.0719453, -0.2289914, 1.4052427]]
        )  # fmt: skip
        lin = x2s @ np.array(self.CAMERA_D50) @ cam
        want = 255 * (1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
        assert got == pytest.approx(want, abs=4)
