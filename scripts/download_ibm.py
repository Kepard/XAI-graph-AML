"""Download the public HI-Small transactions and patterns and verify their SHA-256."""

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
            "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/")
# Filename, expected content prefix, and checksum manifest.
SOURCES = [
    ("HI-Small_Trans.csv", b"Timestamp,From Bank,Account,", "download.json"),
    ("HI-Small_Patterns.txt", b"BEGIN LAUNDERING ATTEMPT", "patterns_download.json"),
]


def download(name, expected_prefix, manifest_name, folder):
    target = folder / name
    manifest = folder / manifest_name
    if target.exists() and manifest.exists():
        expected = json.loads(manifest.read_text())["sha256"]
        with target.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{name} no longer matches its saved checksum.")
        print(f"Verified existing file: {name}", flush=True)
        return
    url = BASE_URL + name
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    size = 0
    last = time.monotonic()
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as f:
        prefix = response.read(1024)
        if not prefix.startswith(expected_prefix):
            raise ValueError(f"The response did not contain the expected IBM file {name}.")
        f.write(prefix)
        digest.update(prefix)
        size += len(prefix)
        while chunk := response.read(1024 * 1024):
            f.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if time.monotonic() - last > 10:
                print(f"{name}: {size / 1_000_000:.0f} MB", flush=True)
                last = time.monotonic()
    partial.replace(target)
    manifest.write_text(json.dumps({
        "source": url, "file": name, "bytes": size,
        "sha256": digest.hexdigest(),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")
    print(f"Downloaded {name} ({size / 1_000_000:.1f} MB) and recorded its SHA-256.")


def main():
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    for name, prefix, manifest in SOURCES:
        download(name, prefix, manifest, folder)


if __name__ == "__main__":
    main()
