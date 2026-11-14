#!/usr/bin/env python3
"""Acquire an immutable, minimal subset of the official Mip-NeRF360 archive.

CPU/network only. HTTP ranges retrieve selected images and reference cameras;
the full archive and official points3D are never acquired. References are for
evaluation and must not be passed to any RGB-only initializer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib


URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
ARCHIVE_SIZE = 12535427936
ETAG = '"cef2ef3aeaf0c062dbe65130bc249870"'
SCENES = {"counter": ("images_2", 240), "stump": ("images_4", 125)}
MAX_RANGE = 64 * 1024 * 1024


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def file_crc(path):
    checksum = 0
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum = zlib.crc32(block, checksum)
    return checksum & 0xffffffff


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def within(root, value):
    value = Path(value)
    value = value if value.is_absolute() else root / value
    value = value.absolute()
    if not value.is_relative_to(root) or value == root:
        raise ValueError("Acquisition paths must be below this project root")
    current = value
    while current != root:
        if current.is_symlink():
            raise ValueError(f"Symlink is not allowed: {current}")
        current = current.parent
    return value


def safe_member(name):
    value = PurePosixPath(name)
    if (not name or value.is_absolute() or ".." in value.parts
            or "\\" in name or ":" in name or name != value.as_posix()):
        raise ValueError(f"Unsafe ZIP member: {name}")
    return value


class HttpRanges:
    def __init__(self):
        self.downloaded_bytes = 0
        self.lock = threading.Lock()

    def check_source(self):
        request = urllib.request.Request(URL, method="HEAD")
        with urllib.request.urlopen(request, timeout=40) as response:
            if (response.status != 200 or response.headers.get("ETag") != ETAG
                    or int(response.headers.get("Content-Length", -1)) != ARCHIVE_SIZE):
                raise ValueError("Official archive identity changed; review before downloading")

    def read(self, start, length):
        if length <= 0 or length > MAX_RANGE or start < 0 or start + length > ARCHIVE_SIZE:
            raise ValueError("Invalid or excessive HTTP range")
        end = start + length - 1
        request = urllib.request.Request(URL, headers={
            "Range": f"bytes={start}-{end}", "If-Match": ETAG,
            "Accept-Encoding": "identity"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    expected = f"bytes {start}-{end}/{ARCHIVE_SIZE}"
                    if (response.status != 206 or response.headers.get("Content-Range") != expected
                            or response.headers.get("ETag") != ETAG):
                        raise ValueError("Source/range mismatch; refuse whole-archive fallback")
                    content = response.read(length + 1)
                    if len(content) != length:
                        raise ValueError("Truncated or oversized HTTP range")
                with self.lock:
                    self.downloaded_bytes += len(content)
                return content
            except urllib.error.HTTPError as error:
                if error.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)
        raise RuntimeError("Unreachable range retry state")


class RemoteZipFile(io.RawIOBase):
    def __init__(self, ranges):
        self.ranges, self.position = ranges, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else ARCHIVE_SIZE + offset
        return self.position

    def read(self, size=-1):
        size = ARCHIVE_SIZE - self.position if size < 0 else min(size, ARCHIVE_SIZE - self.position)
        if size == 0:
            return b""
        content = self.ranges.read(self.position, size)
        self.position += len(content)
        return content


def select_members(infos, scenes):
    selected = []
    seen = set()
    for info in infos:
        name = info.filename
        if name in seen:
            raise ValueError(f"Duplicate ZIP member: {name}")
        seen.add(name)
        path = safe_member(name.rstrip("/"))
        if info.is_dir() or path.parts[0] not in scenes:
            continue
        scene = path.parts[0]
        image_dir = SCENES[scene][0]
        is_image = len(path.parts) == 3 and path.parts[1] == image_dir
        is_reference = name in {f"{scene}/sparse/0/cameras.bin", f"{scene}/sparse/0/images.bin"}
        if is_image or is_reference:
            if info.flag_bits & 1 or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}:
                raise ValueError("Unsupported selected ZIP member")
            selected.append(info)
    for scene in scenes:
        expected = SCENES[scene][1]
        image_count = sum(i.filename.startswith(f"{scene}/{SCENES[scene][0]}/") for i in selected)
        names = {i.filename for i in selected}
        if image_count != expected or not {f"{scene}/sparse/0/cameras.bin", f"{scene}/sparse/0/images.bin"} <= names:
            raise ValueError(f"Unexpected official inventory for {scene}")
    return sorted(selected, key=lambda value: value.filename)


def decode_member(info, span):
    if len(span) < 30:
        raise ValueError("Truncated ZIP local header")
    header = struct.unpack("<4s5H3I2H", span[:30])
    signature, _, flags, method = header[:4]
    name_length, extra_length = header[-2:]
    if signature != b"PK\x03\x04" or flags & 1 or method != info.compress_type:
        raise ValueError("Invalid ZIP local header")
    encoding = "utf-8" if flags & 0x800 else "cp437"
    name = span[30:30 + name_length].decode(encoding)
    if name != info.filename:
        raise ValueError("ZIP local/central name mismatch")
    offset = 30 + name_length + extra_length
    compressed = span[offset:offset + info.compress_size]
    if len(compressed) != info.compress_size:
        raise ValueError("Truncated ZIP member data")
    if method == zipfile.ZIP_STORED:
        content = compressed
    elif method == zipfile.ZIP_DEFLATED:
        decoder = zlib.decompressobj(-15)
        content = decoder.decompress(compressed, info.file_size + 1)
        if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ValueError("Invalid or oversized deflate stream")
    else:
        raise ValueError("Unsupported compression")
    if len(content) != info.file_size or zlib.crc32(content) & 0xffffffff != info.CRC:
        raise ValueError("ZIP size/CRC32 verification failed")
    return content


def acquire_member(root, destination, info, span_length, ranges):
    target = within(root, destination / safe_member(info.filename))
    resumed = target.exists()
    if resumed:
        if not target.is_file() or target.stat().st_nlink != 1:
            raise ValueError("Existing asset is not an independent regular file")
        if target.stat().st_size != info.file_size or file_crc(target) != info.CRC:
            raise ValueError(f"Existing immutable asset differs: {target}")
    else:
        content = decode_member(info, ranges.read(info.header_offset, span_length))
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        if temporary.is_symlink():
            raise ValueError("Unexpected temporary symlink")
        with temporary.open("wb") as stream:
            stream.write(content)
        if target.exists():
            raise FileExistsError("Asset appeared during acquisition")
        os.replace(temporary, target)
    return {"member": info.filename, "path": str(target.relative_to(root)),
            "size_bytes": info.file_size, "compressed_bytes": info.compress_size,
            "crc32": f"{info.CRC:08x}", "sha256": sha256(target), "resumed": resumed}


def bundle_scene(root, destination, cache, scene, records):
    selected = sorted((item for item in records if item["member"].startswith(scene + "/")), key=lambda item: item["member"])
    path = cache / f"mipnerf360-{scene}.tar"
    if path.exists():
        with tarfile.open(path, "r:") as archive:
            members = archive.getmembers()
            if [item.name for item in members] != [item["member"] for item in selected]:
                raise ValueError("Existing bundle member set differs")
            for member, record in zip(members, selected):
                if not member.isfile() or member.size != record["size_bytes"]:
                    raise ValueError("Existing bundle metadata differs")
                stream = archive.extractfile(member)
                checksum = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(block)
                if checksum.hexdigest() != record["sha256"]:
                    raise ValueError("Existing bundle content differs")
    else:
        temporary = path.with_suffix(".tar.part")
        if temporary.is_symlink():
            raise ValueError("Unexpected bundle temporary symlink")
        with tarfile.open(temporary, "w", format=tarfile.PAX_FORMAT) as archive:
            for record in selected:
                source = destination / record["member"]
                member = tarfile.TarInfo(record["member"])
                member.size = record["size_bytes"]
                member.mode = 0o644
                member.mtime = 0
                with source.open("rb") as stream:
                    archive.addfile(member, stream)
        os.replace(temporary, path)
    return {"scene": scene, "path": str(path.relative_to(root)),
            "size_bytes": path.stat().st_size, "sha256": sha256(path), "members": len(selected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--destination", type=Path, default=Path("data/extra/mipnerf360"))
    parser.add_argument("--cache", type=Path, default=Path("cache/mip360"))
    parser.add_argument("--scenes", nargs="+", choices=sorted(SCENES), default=sorted(SCENES))
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args(argv)
    root = args.root.absolute()
    if root.resolve() != root:
        raise ValueError("Project root may not be a symlink")
    if len(args.scenes) != len(set(args.scenes)):
        raise ValueError("Duplicate scene selection")
    destination, cache = within(root, args.destination), within(root, args.cache)
    ranges = HttpRanges()
    ranges.check_source()
    with zipfile.ZipFile(RemoteZipFile(ranges)) as archive:
        infos = archive.infolist()
        central_start = archive.start_dir
    selected = select_members(infos, args.scenes)
    by_offset = sorted(infos, key=lambda item: item.header_offset)
    next_offset = {item.header_offset: (by_offset[i+1].header_offset if i+1 < len(by_offset) else central_start)
                   for i, item in enumerate(by_offset)}
    required = 2 * sum(item.file_size for item in selected) + 64 * 1024 * 1024
    free = shutil.disk_usage(root).free
    if free < required:
        raise OSError(f"Insufficient disk space: need conservative {required} bytes, have {free}")
    cache.mkdir(parents=True, exist_ok=True)
    report_path = cache / "acquisition.json"
    report = {"schema_version": 1, "status": "running", "url": URL,
              "archive_size_bytes": ARCHIVE_SIZE, "etag": ETAG,
              "scenes": args.scenes, "selection": {scene: SCENES[scene][0] for scene in args.scenes},
              "points3D_downloaded": False, "full_archive_downloaded": False,
              "reference_policy": "Official COLMAP cameras for evaluation only; never initialize methods from these cameras/points.",
              "workers": args.workers, "free_disk_bytes_before": free,
              "selected_compressed_bytes": sum(item.compress_size for item in selected),
              "selected_uncompressed_bytes": sum(item.file_size for item in selected),
              "files": [], "bundles": []}
    write_json(report_path, report)
    print(json.dumps({"phase": "inventory", "files": len(selected), "compressed_bytes": report["selected_compressed_bytes"],
                      "uncompressed_bytes": report["selected_uncompressed_bytes"], "free_disk_bytes": free}), flush=True)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(acquire_member, root, destination, item,
                       next_offset[item.header_offset] - item.header_offset, ranges) for item in selected]
            try:
                for future in as_completed(futures):
                    report["files"].append(future.result())
                    if len(report["files"]) % 20 == 0 or len(report["files"]) == len(selected):
                        print(json.dumps({"phase": "acquire", "complete": len(report["files"]), "total": len(selected),
                                          "http_bytes": ranges.downloaded_bytes}), flush=True)
                        write_json(report_path, report)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        report["files"].sort(key=lambda value: value["member"])
        for scene in args.scenes:
            report["bundles"].append(bundle_scene(root, destination, cache, scene, report["files"]))
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        raise
    finally:
        report["http_bytes_received"] = ranges.downloaded_bytes
        write_json(report_path, report)
    print(json.dumps({"phase": "complete", "report": str(report_path), "bundles": report["bundles"]}), flush=True)


if __name__ == "__main__":
    main()
