import io
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_mip360_assets import acquire_member, bundle_scene, decode_member, safe_member, select_members


def fixture():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("counter/images_2/frame.JPG", b"real asset bytes\x00" * 100)
    with zipfile.ZipFile(buffer) as archive:
        info = archive.infolist()[0]
        span = buffer.getvalue()[:archive.start_dir]
    return info, span


class RangeFixture:
    def __init__(self, span):
        self.span, self.calls = span, 0

    def read(self, start, size):
        self.calls += 1
        return self.span[start:start + size]


class MipAssetsTests(unittest.TestCase):
    def test_actual_zip_local_header_and_crc(self):
        info, span = fixture()
        self.assertEqual(decode_member(info, span), b"real asset bytes\x00" * 100)
        with self.assertRaisesRegex(ValueError, "CRC32"):
            info.CRC ^= 1
            decode_member(info, span)
        info, span = fixture()
        broken = bytearray(span)
        broken[30] ^= 1
        with self.assertRaisesRegex(ValueError, "name mismatch"):
            decode_member(info, broken)
        with self.assertRaises(ValueError):
            decode_member(info, span[:30])

    def test_resume_is_verified_and_bundle_contains_only_selected_members(self):
        info, span = fixture()
        ranges = RangeFixture(span)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            destination, cache = root / "data", root / "cache"
            cache.mkdir()
            first = acquire_member(root, destination, info, len(span), ranges)
            second = acquire_member(root, destination, info, len(span), ranges)
            self.assertFalse(first["resumed"])
            self.assertTrue(second["resumed"])
            self.assertEqual(ranges.calls, 1)
            before = bundle_scene(root, destination, cache, "counter", [first])
            after = bundle_scene(root, destination, cache, "counter", [first])
            self.assertEqual(before["sha256"], after["sha256"])
            (destination / info.filename).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "immutable"):
                acquire_member(root, destination, info, len(span), ranges)
            self.assertEqual(ranges.calls, 1)

    def test_selection_excludes_official_points_and_other_image_resolutions(self):
        names = ["counter/images_2/1.JPG", "counter/images_2/2.JPG", "counter/images/1.JPG",
                 "counter/sparse/0/cameras.bin", "counter/sparse/0/images.bin", "counter/sparse/0/points3D.bin"]
        infos = [zipfile.ZipInfo(name) for name in names]
        with patch.dict("p1_mip360_assets.SCENES", {"counter": ("images_2", 2)}):
            selected = select_members(infos, ["counter"])
            self.assertEqual({item.filename for item in selected}, set(names[:2] + names[3:5]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                select_members(infos + infos[:1], ["counter"])

    def test_paths_reject_traversal_and_windows_aliases(self):
        for value in ["../escape", "/absolute", "a/../../escape", "a\\b", "C:/outside", "a//b"]:
            with self.assertRaises(ValueError, msg=value):
                safe_member(value)


if __name__ == "__main__":
    unittest.main()
