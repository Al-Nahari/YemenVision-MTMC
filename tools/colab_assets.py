"""Resumable internet asset downloader for the Colab training notebook.

Downloads are written to the ephemeral Colab disk. Only promoted artifacts
should be copied to Drive by the notebook.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, destination: Path, expected_sha256: str | None = None) -> Path:
    """Download with HTTP resume when possible and verify the optional digest."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "YemenVision-Colab/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=120) as response:
        status = getattr(response, "status", 200)
        mode = "ab" if offset and status == 206 else "wb"
        if mode == "wb":
            offset = 0
        with partial.open(mode) as out:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                out.write(block)
    partial.replace(destination)
    if expected_sha256 and sha256(destination).lower() != expected_sha256.lower():
        destination.unlink(missing_ok=True)
        raise ValueError(f"SHA256 mismatch for {destination.name}")
    return destination


def extract_archive(archive: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                target = (destination / member.filename).resolve()
                if not str(target).startswith(str(destination.resolve())):
                    raise ValueError("unsafe archive path")
            z.extractall(destination)
    elif archive.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            for member in t.getmembers():
                target = (destination / member.name).resolve()
                if not str(target).startswith(str(destination.resolve())):
                    raise ValueError("unsafe archive path")
            t.extractall(destination)
    else:
        raise ValueError(f"unsupported archive: {archive}")
    return destination


def download_manifest(manifest_path: Path, root: Path) -> dict:
    """Download declared HTTP assets; skip completed verified files."""
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = {}
    for item in spec.get("assets", []):
        name = item["name"]
        target = root / item.get("file", name)
        if target.exists() and item.get("sha256") and sha256(target) == item["sha256"]:
            results[name] = {"status": "cached", "path": str(target)}
            continue
        path = download(item["url"], target, item.get("sha256"))
        if item.get("extract_to"):
            extract_archive(path, root / item["extract_to"])
        if item.get("data_target"):
            source = root / item["extract_to"] if item.get("extract_to") else path
            destination = root.parent / item["data_target"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(source, destination)
        results[name] = {"status": "downloaded", "path": str(path)}
    return results
