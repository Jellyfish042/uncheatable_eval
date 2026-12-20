"""Print Uncheatable Eval scores (Original and Style Control) from evaluation JSON logs.

Usage:
    python show_results.py            # reads from ./logs
    python show_results.py my_logs/   # reads from a custom directory
"""
from __future__ import annotations

import base64
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Tuple
import zlib

import numpy as np

MASK_REPO = "Jellyfish042/UncheatableEval-StyleControl-Masks"
PERIOD_RE = re.compile(r"(20\d{2}-\d{2})")
TS_RE = re.compile(r"-(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})\.json$")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def extract_period(data: dict, file_path: Path) -> str:
    for candidate in (str(data.get("data_path", "")), file_path.name, str(file_path.parent)):
        m = PERIOD_RE.search(candidate)
        if m:
            return m.group(1)
    return "unknown"


def extract_category(data: dict) -> str:
    cat = data.get("category")
    if cat:
        return str(cat)
    data_path = str(data.get("data_path", ""))
    return data_path.split("-")[-1] if "-" in data_path else data_path


def extract_model_id(data: dict) -> str:
    name = str(data["model_name_or_path"]).replace("\\", "/").split("/")[-1]
    if name.endswith(".pth"):
        name = name[:-4]
    rev = (data.get("model_args") or {}).get("revision")
    return f"{name}@{rev}" if rev else name


def extract_timestamp(file_path: Path) -> str:
    m = TS_RE.search(file_path.name)
    return m.group(1) if m else ""


def download_official_mask(period: str) -> Tuple[Optional[Path], Optional[str]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("[StyleControl] Install huggingface_hub to automatically download official masks.")
        return None, None

    try:
        manifest_path = Path(
            hf_hub_download(repo_id=MASK_REPO, filename="manifest.json", repo_type="dataset")
        )
        entry = load_json(manifest_path).get(period)
        mask_rel = entry.get("mask") if isinstance(entry, dict) else entry
        if not mask_rel:
            return None, None
        local_path = Path(
            hf_hub_download(repo_id=MASK_REPO, filename=mask_rel, repo_type="dataset")
        )
        return local_path, mask_rel
    except Exception as exc:
        print(f"[StyleControl] Failed to fetch mask for {period} from {MASK_REPO}: {exc}")
        return None, None


def load_mask_npz(mask_path: Path) -> Dict[str, Tuple[np.ndarray, float, Optional[str]]]:
    expected_sha: Dict[str, str] = {}
    masks: Dict[str, Tuple[np.ndarray, float, Optional[str]]] = {}
    with np.load(mask_path, allow_pickle=False) as npz:
        if "per_cat_bytes_sha256" in npz.files:
            raw = npz["per_cat_bytes_sha256"]
            parsed = json.loads(raw.item() if getattr(raw, "ndim", 0) == 0 else str(raw))
            if isinstance(parsed, dict):
                expected_sha.update(parsed)

        for key in npz.files:
            if key == "per_cat_bytes_sha256":
                continue
            arr = np.asarray(npz[key])
            if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.number):
                continue
            w64 = arr.astype(np.float64, copy=False)
            w_sum = float(w64.sum())
            if np.all(np.isfinite(w64)) and not np.any(w64 < 0) and w_sum > 0.0:
                masks[key] = (w64, w_sum, expected_sha.get(key))
    return masks


def compute_style_control_cr(
    data: dict,
    category: str,
    period_masks: Optional[Dict[str, Tuple[np.ndarray, float, Optional[str]]]],
    file_path: Path,
) -> Optional[float]:
    modes = data.get("byte_alignment_modes") or {}
    if isinstance(modes, dict) and modes.get("proportional_fallback", 0) > 0:
        return None

    b64 = data.get("byte_bpb_f16_zlib_b64")
    if b64 is not None and period_masks is not None and category in period_masks:
        w64, w_sum, exp_sha = period_masks[category]
        log_sha = data.get("bytes_sha256")
        if exp_sha is not None and log_sha is not None and log_sha != exp_sha:
            print(f"[StyleControl] Warning: bytes_sha256 mismatch in {file_path.name}; skipping.")
            return None
        np_dtype = np.float16 if data.get("byte_bpb_dtype", "float16") == "float16" else np.float32
        bpb = np.frombuffer(zlib.decompress(base64.b64decode(b64)), dtype=np_dtype).astype(np.float64)
        if bpb.shape != w64.shape:
            print(f"[StyleControl] Warning: length mismatch in {file_path.name}; skipping.")
            return None
        return float(np.dot(w64, bpb) / w_sum) * 12.5

    if data.get("style_control_compression_rate") is not None:
        return float(data["style_control_compression_rate"])
    if data.get("style_control_bpb") is not None:
        return float(data["style_control_bpb"]) * 12.5
    return None


def print_table(headers: List[str], rows: List[List[str]], right_align: set[int]) -> None:
    widths = [len(h) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))

    def fmt(cells: List[str]) -> str:
        return "  ".join(
            cell.rjust(widths[i]) if i in right_align else cell.ljust(widths[i])
            for i, cell in enumerate(cells)
        )

    line = fmt(headers)
    print(line)
    print("-" * len(line))
    for r in rows:
        print(fmt(r))


def show_results(log_dir: str = "logs") -> None:
    root = Path(log_dir)
    if not root.exists():
        raise FileNotFoundError(f"Log directory not found: {root}")
    files = (
        [root]
        if root.is_file()
        else sorted(f for f in root.rglob("*.json") if not f.name.endswith("_meta.json"))
    )
    if not files:
        print(f"No evaluation JSON files found in: {root}")
        return

    latest: Dict[Tuple[str, str, str], Tuple[str, Path, dict]] = {}
    for fp in files:
        try:
            data = load_json(fp)
        except Exception:
            continue
        if "model_name_or_path" not in data or "compression_rate" not in data:
            continue
        key = (extract_period(data, fp), extract_model_id(data), extract_category(data))
        ts = extract_timestamp(fp)
        if key not in latest or (ts, fp.name) > (latest[key][0], latest[key][1].name):
            latest[key] = (ts, fp, data)

    if not latest:
        print(f"No valid Uncheatable Eval log files found in: {root}")
        return

    by_period: Dict[str, Dict[str, Dict[str, Tuple[Path, dict]]]] = defaultdict(lambda: defaultdict(dict))
    for (period, model_id, cat), (_, fp, data) in latest.items():
        by_period[period][model_id][cat] = (fp, data)

    for period in sorted(by_period.keys(), reverse=True):
        models_map = by_period[period]
        all_cats = sorted({c for cats in models_map.values() for c in cats.keys()})

        needs_mask = any(
            d.get("byte_bpb_f16_zlib_b64") is not None
            for cats in models_map.values()
            for _, d in cats.values()
        )
        period_masks = None
        mask_rel = None
        if needs_mask:
            local_mask, mask_rel = download_official_mask(period)
            if local_mask is not None:
                period_masks = load_mask_npz(local_mask)

        summary = []
        for model_id, cat_entries in models_map.items():
            params = None
            raw_vals, sc_vals = [], []
            for cat, (fp, data) in cat_entries.items():
                if params is None and data.get("parameters count") is not None:
                    params = float(data["parameters count"])
                raw_vals.append(float(data["compression_rate"]))
                sc_cr = compute_style_control_cr(data, cat, period_masks, fp)
                if sc_cr is not None:
                    sc_vals.append(sc_cr)

            raw_mean = float(np.mean(raw_vals)) if raw_vals else None
            sc_mean = float(np.mean(sc_vals)) if len(sc_vals) == len(raw_vals) and sc_vals else None
            summary.append((model_id, params, len(raw_vals), raw_mean, sc_mean))

        has_sc = any(r[4] is not None for r in summary)
        summary.sort(key=lambda r: (r[4] is None, r[4] if r[4] is not None else float("inf")) if has_sc else (r[3] is None, r[3] or float("inf")))

        print(f"\n=== Uncheatable Eval {period} | Compression Ratio (%), lower is better ===")
        if mask_rel:
            print(f"Style Control mask: {MASK_REPO}/{mask_rel}")
        print()

        headers = ["Model", "Params (B)", "Cats", "Original (%)"] + (["Style Control (%)"] if has_sc else [])
        right_cols = {1, 2, 3, 4} if has_sc else {1, 2, 3}
        rows = []
        for model_id, params, n_cats, raw_mean, sc_mean in summary:
            row = [
                model_id,
                f"{params:.2f}" if params is not None else "-",
                f"{n_cats}/{len(all_cats)}",
                f"{raw_mean:.4f}" if raw_mean is not None else "-",
            ]
            if has_sc:
                row.append(f"{sc_mean:.4f}" if sc_mean is not None else "-")
            rows.append(row)
        print_table(headers, rows, right_cols)


if __name__ == "__main__":
    show_results(sys.argv[1] if len(sys.argv) > 1 else "logs")
