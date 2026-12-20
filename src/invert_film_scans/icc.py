##############################################################################
#
# Name: icc.py
#
# Function:
#       IccProfile class: builds small matrix/TRC ICC v2 display profiles;
#       CameraProfile class: an ICC v2 input profile for linear camera RGB
#
# Copyright notice and license:
#       See LICENSE.md
#
# Author:
#       Terry Moore
#
##############################################################################

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IccProfile:
    """A matrix/TRC RGB display profile (ICC v2.1).

    The output TIFFs need an embedded profile. We build our own instead of
    shipping Adobe's file: the colorants, white point and tone curve are
    the published Adobe RGB (1998) values, so color-managed applications
    treat the data identically.
    """

    description: str
    copyright: str
    white: tuple[float, float, float]
    red: tuple[float, float, float]
    green: tuple[float, float, float]
    blue: tuple[float, float, float]
    gamma: float

    # PCS illuminant (D50), required in every profile header
    D50 = (0.9642, 1.0, 0.8249)
    D65 = (0.950455, 1.0, 1.08905)
    BRADFORD = np.array(
        [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
    )

    @classmethod
    def linear_camera(cls, xyz_to_camera: np.ndarray) -> CameraProfile:
        """Return a linear profile for raw camera RGB.

        `xyz_to_camera` is the camera's 3 x 3 matrix from XYZ (D65) to raw
        camera RGB, as LibRaw reports it. It is scaled so that D65 white
        brings the most sensitive channel to 1.0. Camera (1, 1, 1) is not
        neutral: without white balance, the data keeps the color of the
        light source.
        """
        m = np.asarray(xyz_to_camera, dtype=float)[:3, :3]
        m = m / (m @ np.array(cls.D65)).max()
        cam_to_xyz = np.linalg.inv(m)
        b = cls.BRADFORD
        adapt = np.linalg.inv(b) @ np.diag((b @ cls.D50) / (b @ cls.D65)) @ b
        return CameraProfile(
            description="camera RGB, linear (invert-film-scans)",
            copyright="No copyright, use freely",
            to_xyz=adapt @ cam_to_xyz,
        )

    @classmethod
    def adobe_rgb_compatible(cls) -> IccProfile:
        """Return a profile with the Adobe RGB (1998) primaries and gamma."""
        return cls(
            description="Adobe RGB (1998) compatible (invert-film-scans)",
            copyright="No copyright, use freely",
            white=(0.950455, 1.0, 1.08905),
            red=(0.609741, 0.311111, 0.019470),
            green=(0.205276, 0.625671, 0.060867),
            blue=(0.149185, 0.063217, 0.744568),
            gamma=563 / 256,
        )

    @staticmethod
    def _s15f16(v: float) -> bytes:
        return struct.pack(">i", round(v * 65536))

    @classmethod
    def _xyz(cls, v: tuple[float, float, float]) -> bytes:
        return b"XYZ " + b"\0" * 4 + b"".join(cls._s15f16(c) for c in v)

    def _curv(self) -> bytes:
        # one entry: gamma as u8Fixed8Number
        return b"curv" + b"\0" * 4 + struct.pack(">IH", 1, round(self.gamma * 256))

    @staticmethod
    def _text(s: str) -> bytes:
        return b"text" + b"\0" * 4 + s.encode("ascii") + b"\0"

    @staticmethod
    def _desc(s: str) -> bytes:
        a = s.encode("ascii") + b"\0"
        # ASCII part, then empty Unicode and ScriptCode parts
        unicode_part = b"\0" * 8  # language code and count
        script_part = b"\0" * 3 + b"\0" * 67  # code, count, and 67-byte string
        return b"desc" + b"\0" * 4 + struct.pack(">I", len(a)) + a + unicode_part + script_part

    def to_bytes(self) -> bytes:
        """Serialize the profile."""
        curv = self._curv()
        tags = [
            (b"desc", self._desc(self.description)),
            (b"cprt", self._text(self.copyright)),
            (b"wtpt", self._xyz(self.white)),
            (b"rXYZ", self._xyz(self.red)),
            (b"gXYZ", self._xyz(self.green)),
            (b"bXYZ", self._xyz(self.blue)),
            (b"rTRC", curv),
            (b"gTRC", curv),
            (b"bTRC", curv),
        ]
        return self._assemble(b"mntr", tags)

    @classmethod
    def _assemble(cls, device_class: bytes, tags: list[tuple[bytes, bytes]]) -> bytes:
        """Return an RGB/XYZ v2.1 profile of the given class holding `tags`."""
        data_start = 128 + 4 + 12 * len(tags)
        table = b""
        data = b""
        for sig, body in tags:
            while (data_start + len(data)) % 4:
                data += b"\0"
            table += sig + struct.pack(">II", data_start + len(data), len(body))
            data += body
        body = struct.pack(">I", len(tags)) + table + data
        size = 128 + len(body)
        header = (
            struct.pack(">I", size)
            + b"none"  # preferred CMM: none
            + bytes([2, 0x10, 0, 0])  # version 2.1
            + device_class
            + b"RGB XYZ "
            + struct.pack(">6H", 2026, 1, 1, 0, 0, 0)
            + b"acsp"
            + b"\0" * 4  # platform
            + b"\0" * 4  # flags
            + b"\0" * 4  # manufacturer
            + b"\0" * 4  # model
            + b"\0" * 8  # attributes
            + struct.pack(">I", 0)  # rendering intent: perceptual
            + b"".join(cls._s15f16(c) for c in cls.D50)
            + b"\0" * 4  # creator
            + b"\0" * 44  # profile ID and reserved
        )
        return header + body


@dataclass(frozen=True)
class CameraProfile:
    """An ICC v2 input profile for linear, unbalanced camera RGB.

    The transform is a 3 x 3 matrix from camera RGB to XYZ (D50), held in
    an A2B0 lut16 table rather than in colorant tags. A matrix/TRC profile
    implies that device (1, 1, 1) is white, so its colorants should sum to
    D50; camera (1, 1, 1) is not white, and ColorSync rescales colorants
    that break the rule, which turns the averaged negatives green in
    Preview. A table carries no such implication.

    The CLUT holds the matrix exactly at each grid point, so interpolation
    reproduces it wherever no grid point is clipped to the lut16 XYZ range
    (0 to 65535/32768). Camera (1, 1, 1) and saturated blues fall outside
    it; negatives reach about X = 1.3, well inside.
    """

    description: str
    copyright: str
    to_xyz: np.ndarray  # camera RGB to XYZ (D50), 3 x 3
    GRID = 17

    def to_bytes(self) -> bytes:
        """Serialize the profile."""
        tags = [
            (b"desc", IccProfile._desc(self.description)),
            (b"cprt", IccProfile._text(self.copyright)),
            (b"wtpt", IccProfile._xyz(IccProfile.D50)),
            (b"A2B0", self._lut16()),
        ]
        return IccProfile._assemble(b"scnr", tags)

    def _lut16(self) -> bytes:
        g = np.linspace(0, 1, self.GRID)
        # the first input channel varies slowest
        rgb = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        xyz = rgb @ np.asarray(self.to_xyz, dtype=float).T
        clut = np.clip(np.round(xyz * 32768), 0, 65535).astype(">u2")
        ramp = np.array([0, 65535], dtype=">u2").tobytes() * 3
        identity = (1, 0, 0, 0, 1, 0, 0, 0, 1)
        return (
            b"mft2"
            + b"\0" * 4
            + bytes([3, 3, self.GRID, 0])
            + b"".join(IccProfile._s15f16(v) for v in identity)
            + struct.pack(">HH", 2, 2)
            + ramp
            + clut.tobytes()
            + ramp
        )
