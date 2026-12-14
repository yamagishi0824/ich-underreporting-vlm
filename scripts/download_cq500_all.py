#!/usr/bin/env python3
"""Download and extract all 491 CQ500 studies from Qure S3 (skipping already-present cases)."""
from __future__ import annotations

import concurrent.futures
import csv
import os
import time
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1] / "data/cq500"
READS_CSV = BASE_DIR / "reads.csv"
ZIPS_DIR = BASE_DIR / "zips"
DICOM_DIR = BASE_DIR / "dicom"
S3_BASE = "https://s3.ap-south-1.amazonaws.com/qure.headct.study"


def _drop_page_cache(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def download_and_extract(name: str) -> tuple[str, str]:
    zip_path = ZIPS_DIR / f"{name}.zip"
    out_dir = DICOM_DIR / name
    url = f"{S3_BASE}/{name}.zip"

    # Skip if already extracted with DICOM files and valid zip
    if out_dir.exists() and any(out_dir.rglob("*.dcm")) and zip_path.exists() and zip_path.stat().st_size > 1024:
        return name, "skipped (already present)"

    need_dl = True
    if zip_path.exists() and zip_path.stat().st_size > 1024:
        try:
            with zipfile.ZipFile(zip_path) as zf:
                if zf.testzip() is None:
                    need_dl = False
        except zipfile.BadZipFile:
            need_dl = True

    if need_dl:
        tmp_path = zip_path.with_suffix(".zip.part")
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                urllib.request.urlretrieve(url, tmp_path)
                with zipfile.ZipFile(tmp_path) as zf:
                    if zf.testzip() is not None:
                        raise zipfile.BadZipFile("Corrupt entry in downloaded zip")
                tmp_path.replace(zip_path)
                last_err = None
                break
            except Exception as e:
                last_err = e
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                time.sleep(2 * attempt)
        if last_err is not None:
            raise last_err

    if not out_dir.exists() or not any(out_dir.rglob("*.dcm")):
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out_dir)

    _drop_page_cache(zip_path)
    n_dcm = sum(1 for _ in out_dir.rglob("*.dcm"))
    mb = zip_path.stat().st_size / 1e6
    return name, f"{mb:.1f} MB, {n_dcm} dcm"


def main() -> None:
    ZIPS_DIR.mkdir(parents=True, exist_ok=True)
    DICOM_DIR.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(open(READS_CSV)))
    names = [r["name"] for r in rows]
    print(f"Total CQ500 cases in reads.csv: {len(names)}", flush=True)

    t0 = time.time()
    ok = 0
    skipped = 0
    errors: list[tuple[str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_and_extract, n): n for n in names}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            n = futs[fut]
            try:
                name, info = fut.result()
                if "skipped" in info:
                    skipped += 1
                else:
                    ok += 1
                if done % 25 == 0 or done == len(names):
                    elapsed = time.time() - t0
                    print(
                        f"  [{done:3d}/{len(names)}] ok={ok} skipped={skipped} err={len(errors)} "
                        f"elapsed={elapsed:.0f}s (last: {name}: {info})",
                        flush=True,
                    )
            except Exception as e:
                errors.append((n, str(e)))
                print(f"  [{done:3d}/{len(names)}] ERROR {n}: {e}", flush=True)

    print(
        f"Done in {time.time()-t0:.1f}s: downloaded={ok}, skipped={skipped}, errors={len(errors)}",
        flush=True,
    )
    if errors:
        for n, e in errors:
            print(f"  FAILED: {n}: {e}", flush=True)


if __name__ == "__main__":
    main()
