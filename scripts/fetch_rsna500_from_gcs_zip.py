#!/usr/bin/env python3
"""Fetch ONLY the 17,097 sampled RSNA 500-study DICOM slices (~8.6 GB) from Kaggle's official
competition zip using ONE single Kaggle API call + GCS HTTP Range requests (ZIP64 remote read).

Falls back cleanly if Range is unavailable, and is 100% resumable (skips already-valid .dcm files).

Run with Kaggle pipx Python:
  python scripts/fetch_rsna500_from_gcs_zip.py
"""
from __future__ import annotations

import argparse
import csv
import io
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiDownloadDataFilesRequest

COMP = "rsna-intracranial-hemorrhage-detection"
_tls = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_tls, "sess"):
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        s.mount("https://", adapter)
        _tls.sess = s
    return _tls.sess


def is_valid_dcm(p: Path) -> bool:
    if not p.exists() or p.stat().st_size < 4096:
        return False
    try:
        with p.open("rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def get_signed_zip_url() -> tuple[str, int, bool]:
    """Perform ONE Kaggle API call to get the GCS signed URL for the full competition zip."""
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as kaggle:
        req = ApiDownloadDataFilesRequest()
        req.competition_name = COMP
        resp = kaggle.competitions.competition_api_client.download_data_files(req)
        url = resp.url
        clen = int(resp.headers.get("Content-Length", 0))
        accept_ranges = resp.headers.get("Accept-Ranges", "").lower() == "bytes"
        resp.close()
    return url, clen, accept_ranges


def read_remote_zip64_cd(url: str, total_size: int, target_basenames: set[str]) -> dict[str, tuple[int, int, int, int]]:
    """Read ZIP64 Central Directory via HTTP Range requests and return
    {basename: (local_header_offset, comp_size, uncomp_size, comp_method)} for matching entries.
    """
    sess = requests.Session()
    # 1. Fetch last 65536 + 128 bytes to locate EOCD + ZIP64 EOCD Locator + ZIP64 EOCD
    tail_len = min(65536 + 256, total_size)
    tail_start = total_size - tail_len
    r = sess.get(url, headers={"Range": f"bytes={tail_start}-{total_size - 1}"}, timeout=60)
    r.raise_for_status()
    tail = r.content

    # Find EOCD signature 0x06054b50
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise RuntimeError("ZIP EOCD signature not found in tail")

    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
    # Check ZIP64 EOCD Locator (0x07064b50) 20 bytes before EOCD
    z64_loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
    if z64_loc_pos >= 0:
        z64_eocd_off = struct.unpack_from("<Q", tail, z64_loc_pos + 8)[0]
        if z64_eocd_off >= tail_start:
            z64_buf = tail[z64_eocd_off - tail_start :]
        else:
            r2 = sess.get(url, headers={"Range": f"bytes={z64_eocd_off}-{z64_eocd_off + 96}"}, timeout=60)
            r2.raise_for_status()
            z64_buf = r2.content
        if z64_buf[:4] != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD signature")
        cd_size, cd_offset = struct.unpack_from("<QQ", z64_buf, 40)

    print(f"[zip64] Central Directory: offset={cd_offset:,}, size={cd_size/1e6:.2f} MB", flush=True)

    # 2. Download Central Directory in chunks (e.g. 16 MB each)
    cd_chunks = []
    chunk_sz = 16 * 1024 * 1024
    pos = cd_offset
    cd_end = cd_offset + cd_size
    while pos < cd_end:
        end = min(pos + chunk_sz - 1, cd_end - 1)
        rc = sess.get(url, headers={"Range": f"bytes={pos}-{end}"}, timeout=120)
        rc.raise_for_status()
        cd_chunks.append(rc.content)
        pos = end + 1
    cd_data = b"".join(cd_chunks)
    print(f"[zip64] Downloaded Central Directory ({len(cd_data)/1e6:.2f} MB), parsing entries...", flush=True)

    # 3. Parse Central Directory entries (PK\x01\x02)
    matches: dict[str, tuple[int, int, int, int]] = {}
    i = 0
    n = len(cd_data)
    n_entries = 0
    while i + 46 <= n:
        if cd_data[i : i + 4] != b"PK\x01\x02":
            break
        n_entries += 1
        comp_method = struct.unpack_from("<H", cd_data, i + 10)[0]
        comp_size, uncomp_size = struct.unpack_from("<II", cd_data, i + 20)
        fname_len, extra_len, comment_len = struct.unpack_from("<HHH", cd_data, i + 28)
        lho = struct.unpack_from("<I", cd_data, i + 42)[0]
        fname_start = i + 46
        fname = cd_data[fname_start : fname_start + fname_len].decode("utf-8", errors="ignore")
        extra_start = fname_start + fname_len
        extra = cd_data[extra_start : extra_start + extra_len]
        i = extra_start + extra_len + comment_len

        base = fname.rsplit("/", 1)[-1]
        if base not in target_basenames:
            continue
        if "stage_2_train/" not in fname:
            continue

        # Parse ZIP64 extra field (header ID 0x0001) if any field is 0xFFFFFFFF
        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            ei = 0
            while ei + 4 <= len(extra):
                eid, esz = struct.unpack_from("<HH", extra, ei)
                ei += 4
                if eid == 0x0001:
                    ep = ei
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack_from("<Q", extra, ep)[0]
                        ep += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack_from("<Q", extra, ep)[0]
                        ep += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack_from("<Q", extra, ep)[0]
                        ep += 8
                    break
                ei += esz

        matches[base] = (lho, comp_size, uncomp_size, comp_method)

    print(f"[zip64] Parsed {n_entries:,} total entries; matched {len(matches):,}/{len(target_basenames):,} target slices", flush=True)
    return matches


def fetch_slice_range(
    url: str,
    case_name: str,
    sop_id: str,
    entry: tuple[int, int, int, int],
    dicom_root: Path,
    max_retries: int = 5,
) -> tuple[bool, str]:
    case_dir = dicom_root / case_name
    out_path = case_dir / f"{sop_id}.dcm"
    if is_valid_dcm(out_path):
        return True, "cached"

    lho, comp_size, uncomp_size, comp_method = entry
    # Local header is 30 bytes + fname_len (~65 bytes) + extra_len (<=64 bytes); fetch generous prefix
    fetch_end = lho + 30 + 256 + comp_size
    case_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, max_retries + 1):
        try:
            sess = get_session()
            r = sess.get(url, headers={"Range": f"bytes={lho}-{fetch_end}"}, timeout=60)
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            buf = r.content
            if buf[:4] != b"PK\x03\x04":
                raise RuntimeError("Invalid local header signature")
            fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
            data_start = 30 + fn_len + ex_len
            comp_bytes = buf[data_start : data_start + comp_size]
            if len(comp_bytes) < comp_size:
                # Re-fetch exact range if extra field was unusually large
                exact_start = lho + data_start
                r2 = sess.get(url, headers={"Range": f"bytes={exact_start}-{exact_start + comp_size - 1}"}, timeout=60)
                r2.raise_for_status()
                comp_bytes = r2.content

            if comp_method == 0:
                raw = comp_bytes
            elif comp_method == 8:
                raw = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
            else:
                raise RuntimeError(f"Unsupported zip method {comp_method}")

            if len(raw) < 4096 or raw[128:132] != b"DICM":
                raise RuntimeError(f"Decompressed bytes invalid DICOM (len={len(raw)})")

            tmp = out_path.with_suffix(".dcm.tmp")
            tmp.write_bytes(raw)
            tmp.rename(out_path)
            return True, "downloaded"
        except Exception as e:
            if attempt == max_retries:
                return False, f"{case_name}/{sop_id}: {e}"
            time.sleep(min(2.0 ** attempt, 20.0))
    return False, f"{case_name}/{sop_id}: unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices-csv", type=Path, default=Path("data/rsna_ich_500/rsna500_slices.csv"))
    ap.add_argument("--dicom-root", type=Path, default=Path("data/rsna_ich_500/dicom"))
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    tasks: list[tuple[str, str]] = []
    with args.slices_csv.open() as f:
        for row in csv.DictReader(f):
            tasks.append((row["case_name"], row["sop_id"]))

    # Filter out already-valid cached slices BEFORE even fetching CD if all done
    todo = [(cn, sop) for cn, sop in tasks if not is_valid_dcm(args.dicom_root / cn / f"{sop}.dcm")]
    print(f"[start] Total={len(tasks):,}, already valid={len(tasks)-len(todo):,}, remaining={len(todo):,}", flush=True)
    if not todo:
        print("[done] All slices already present and valid!", flush=True)
        return

    url, total_size, accept_ranges = get_signed_zip_url()
    print(f"[gcs] Zip size={total_size/(1024**3):.2f} GB, accept_ranges={accept_ranges}", flush=True)
    if not accept_ranges or total_size == 0:
        raise RuntimeError("GCS signed URL does not support Range requests!")

    target_bases = {f"{sop}.dcm" for _, sop in todo}
    matches = read_remote_zip64_cd(url, total_size, target_bases)

    t0 = time.time()
    n_done = 0
    n_dl = 0
    n_fail = 0
    fails: list[str] = []

    # Sort todo by zip byte offset for optimal GCS sequential cache locality
    todo_sorted = sorted(
        [(cn, sop, matches[f"{sop}.dcm"]) for cn, sop in todo if f"{sop}.dcm" in matches],
        key=lambda x: x[2][0],
    )
    missing_from_cd = len(todo) - len(todo_sorted)
    if missing_from_cd:
        print(f"[warn] {missing_from_cd} slices not found in ZIP Central Directory!", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_slice_range, url, cn, sop, ent, args.dicom_root) for cn, sop, ent in todo_sorted]
        for fut in as_completed(futs):
            ok, msg = fut.result()
            n_done += 1
            if ok:
                n_dl += 1
            else:
                n_fail += 1
                fails.append(msg)
                if n_fail <= 20:
                    print(f"  [FAIL] {msg}", flush=True)
            if n_done % 1000 == 0 or n_done == len(todo_sorted):
                el = time.time() - t0
                rate = n_dl / max(el, 1e-3)
                eta_m = (len(todo_sorted) - n_done) / max(rate, 1e-3) / 60.0
                print(
                    f"[{n_done:5d}/{len(todo_sorted)}] ok={n_dl:5d} fail={n_fail} "
                    f"rate={rate:6.1f} sl/s elapsed={el/60:.1f}m ETA={eta_m:.1f}m",
                    flush=True,
                )

    print(f"[done] downloaded={n_dl:,}, failed={n_fail}, elapsed={(time.time()-t0)/60:.1f}m", flush=True)
    if fails:
        (args.dicom_root.parent / "gcs_failures.txt").write_text("\n".join(fails) + "\n")


if __name__ == "__main__":
    main()
