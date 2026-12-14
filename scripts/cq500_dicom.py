#!/usr/bin/env python3
"""CQ500 DICOM series selection and MedGemma 3-window HU-to-RGB preprocessing."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import tempfile
import zipfile
import zlib
import numpy as np
from PIL import Image
import pydicom

# Official MedGemma CT 3-window HU specification:
#   R: wide/bone-lung [-1024, 1024]
#   G: soft tissue    [-135, 215]
#   B: brain          [0, 80] (WL=40, WW=80)
MEDGEMMA_CT_WINDOWS = [(-1024.0, 1024.0), (-135.0, 215.0), (0.0, 80.0)]

CONTRAST_PAT = re.compile(
    r"(post\s*contrast|4cc|150cc|d3d|angio|\bcta\b|venogram|\bctv\b|perfusion|contrast\s*enhanced|\boral\b|\biv\b)",
    re.IGNORECASE,
)
BONE_PAT = re.compile(r"(\bbone\b|boneplus|sharp|edge|\bec\b|\byd\b)", re.IGNORECASE)


@dataclass
class SeriesCandidate:
    path: Path
    name: str
    desc: str
    kernel: str
    slice_thickness: float
    num_slices: int
    z_span: float
    is_axial: bool
    is_contrast: bool
    is_bone: bool


def _is_contrast_series(folder_name: str, desc: str, ds: pydicom.Dataset) -> bool:
    text = f"{folder_name} {desc}"
    if re.search(r"pre\s*contrast|plain|non[\s-]*contrast", text, re.IGNORECASE):
        if not re.search(r"post\s*contrast", text, re.IGNORECASE):
            return False
    if CONTRAST_PAT.search(text):
        return True
    agent = str(getattr(ds, "ContrastBolusAgent", "") or "").strip()
    if agent and agent.lower() not in {"none", "no", "n/a", ""}:
        return True
    return False


def _is_bone_series(folder_name: str, desc: str, kernel: str) -> bool:
    text = f"{folder_name} {desc} {kernel}"
    return bool(BONE_PAT.search(text))


def inspect_case_series(case_dir: Path) -> list[SeriesCandidate]:
    series_dirs = sorted(set(p.parent for p in case_dir.rglob("*.dcm")))
    cands: list[SeriesCandidate] = []
    for sd in series_dirs:
        dcms = sorted(sd.glob("*.dcm"))
        if len(dcms) < 5:
            continue
        ds0 = pydicom.dcmread(dcms[0], stop_before_pixels=True)
        zs: list[float] = []
        for p in dcms:
            d = pydicom.dcmread(p, stop_before_pixels=True)
            ipp = getattr(d, "ImagePositionPatient", None)
            if ipp is not None:
                zs.append(float(ipp[2]))
        z_span = (max(zs) - min(zs)) if len(zs) >= 2 else 0.0
        desc = str(getattr(ds0, "SeriesDescription", "") or "")
        kern = str(getattr(ds0, "ConvolutionKernel", "") or "")
        try:
            st = float(getattr(ds0, "SliceThickness", 0.0) or 0.0)
        except (TypeError, ValueError):
            st = 0.0
        iop = getattr(ds0, "ImageOrientationPatient", None)
        is_axial = bool(
            iop is not None and abs(float(iop[0])) > 0.8 and abs(float(iop[4])) > 0.8
        )
        cands.append(
            SeriesCandidate(
                path=sd,
                name=sd.name,
                desc=desc,
                kernel=kern,
                slice_thickness=st,
                num_slices=len(dcms),
                z_span=z_span,
                is_axial=is_axial,
                is_contrast=_is_contrast_series(sd.name, desc, ds0),
                is_bone=_is_bone_series(sd.name, desc, kern),
            )
        )
    return cands


def select_best_ncct_series(case_dir: Path) -> SeriesCandidate:
    cands = inspect_case_series(case_dir)
    if not cands:
        raise RuntimeError(f"No DICOM series found in {case_dir}")

    # Filter: axial, non-contrast, non-bone
    pool = [c for c in cands if c.is_axial and not c.is_contrast and not c.is_bone]
    if not pool:
        pool = [c for c in cands if c.is_axial and not c.is_contrast]
    if not pool:
        pool = [c for c in cands if not c.is_contrast]
    if not pool:
        pool = cands

    # Prefer head-CT Z-span (110-220 mm) so chest/abdomen/whole-body trauma series in the same study
    # are never chosen over the actual non-contrast head CT!
    head_sized = [c for c in pool if 110.0 <= c.z_span <= 220.0]
    if head_sized:
        pool = head_sized

    max_z = max(c.z_span for c in pool)
    # Keep full-coverage candidates within 15mm of the largest Z-span
    full_cov = [c for c in pool if c.z_span >= max_z - 15.0]
    if not full_cov:
        full_cov = pool

    # Prefer standard clinical thick/medium slices (~2.5-5.5mm, 24-65 slices) over ultra-thin 0.625mm
    # so we avoid noisy 0.625mm slices when 5mm/3mm brain reconstruction exists; otherwise pick highest Z-span.
    def score(c: SeriesCandidate) -> tuple[int, int, float, int]:
        is_clinical_thick = 1 if (2.0 <= c.slice_thickness <= 6.0 and 20 <= c.num_slices <= 70) else 0
        # Prefer ~32 slices among clinical thick series (higher z_span wins tie)
        near_5mm = 1 if (4.0 <= c.slice_thickness <= 5.5) else 0
        return (is_clinical_thick, near_5mm, round(c.z_span, 1), -abs(c.num_slices - 32))

    full_cov.sort(key=score, reverse=True)
    return full_cov[0]


def _window_norm(hu: np.ndarray, lo: float, hi: float) -> np.ndarray:
    arr = np.clip(hu, lo, hi).astype(np.float32)
    arr = (arr - lo) / (hi - lo) * 255.0
    return np.round(arr, 0).astype(np.uint8)


def hu_to_medgemma_rgb(hu: np.ndarray) -> Image.Image:
    rgb = np.stack([_window_norm(hu, lo, hi) for lo, hi in MEDGEMMA_CT_WINDOWS], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def load_series_slices(series_dir: Path, max_slices: int = 32) -> tuple[list[Image.Image], dict]:
    dcms = list(series_dir.glob("*.dcm"))
    records = []
    for p in dcms:
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        ipp = getattr(ds, "ImagePositionPatient", None)
        z = float(ipp[2]) if ipp is not None else float(getattr(ds, "InstanceNumber", 0))
        inst = int(getattr(ds, "InstanceNumber", 0) or 0)
        records.append((z, inst, p))
    # Sort inferior -> superior by Z coordinate
    records.sort(key=lambda x: (x[0], x[1]))

    total = len(records)
    if total > max_slices:
        idx = np.linspace(0, total - 1, max_slices)
        idx = np.round(idx).astype(int)
        chosen = [records[i] for i in idx]
    else:
        chosen = records

    images: list[Image.Image] = []
    for _, _, p in chosen:
        ds = pydicom.dcmread(p)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        hu = arr * slope + intercept
        images.append(hu_to_medgemma_rgb(hu))

    meta = {
        "total_slices_in_series": total,
        "sampled_slices": len(images),
        "z_min": records[0][0],
        "z_max": records[-1][0],
        "z_span_mm": round(records[-1][0] - records[0][0], 1),
    }
    return images, meta


def _recover_truncated_zip(zip_path: Path, out_dir: Path) -> int:
    data = zip_path.read_bytes()
    pos = 0
    ok = 0
    while True:
        idx = data.find(b"PK\x03\x04", pos)
        if idx < 0 or idx + 30 > len(data):
            break
        ver, flags, comp, mtime, mdate, crc, csize, usize, nlen, elen = struct.unpack_from("<HHHHHIIIHH", data, idx + 4)
        fname_start = idx + 30
        fname_end = fname_start + nlen
        dstart = fname_end + elen
        fname = data[fname_start:fname_end].decode("utf-8", "replace")
        if fname.endswith("/"):
            pos = dstart
            continue
        try:
            if comp == 8:
                decomp = zlib.decompressobj(-15)
                if csize > 0:
                    raw = decomp.decompress(data[dstart : dstart + csize]) + decomp.flush()
                    pos = dstart + csize
                else:
                    raw = decomp.decompress(data[dstart:]) + decomp.flush()
                    pos = len(data) - len(decomp.unused_data)
            elif comp == 0:
                raw = data[dstart : dstart + csize]
                pos = dstart + csize
            else:
                pos = dstart + max(csize, 1)
                continue
            if crc and (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
                continue
            dest = out_dir / fname
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            ok += 1
        except Exception:
            pos = idx + 4
    return ok


@contextmanager
def open_case_dicom_dir(case_name: str, dicom_dir: Path, zips_dir: Path | None = None):
    existing = dicom_dir / case_name
    if existing.exists() and any(existing.rglob("*.dcm")):
        yield existing
        return
    if zips_dir is None:
        raise FileNotFoundError(f"No DICOM dir for {case_name} in {dicom_dir}")
    zip_path = zips_dir / f"{case_name}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing zip {zip_path}")
    with tempfile.TemporaryDirectory(prefix=f"cq500_{case_name}_") as td:
        tmp_dir = Path(td)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp_dir)
        except zipfile.BadZipFile:
            _recover_truncated_zip(zip_path, tmp_dir)
        yield tmp_dir


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1] / "data/cq500/dicom"
    for case in sorted(base.iterdir(), key=lambda p: int(p.name.split("-")[-1])):
        best = select_best_ncct_series(case)
        imgs, meta = load_series_slices(best.path, max_slices=32)
        print(
            f"{case.name:14s} | {best.name:25s} | st={best.slice_thickness:4.2f} "
            f"| n={meta['total_slices_in_series']:3d}->{meta['sampled_slices']:2d} "
            f"| zspan={meta['z_span_mm']:5.1f}mm | img0={imgs[0].size}"
        )
