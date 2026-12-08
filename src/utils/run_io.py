"""Run store: single source of truth for every experiment under results/runs/<exp_id>/.

Files per run:
  config.yaml           resolved hyperparameters and dataset flags
  env_meta.json         git commit + dirty flag, seed, torch/CUDA, GPU, wall-clock, peak VRAM
  train_history.csv     epoch, train_loss, val_loss, val_macro_auroc, val_clean_far95, lr, epoch_sec
  val_preds.npz         Fold 9 probabilities / logits / targets / record_ids / patient_ids per condition
  thresholds_fold9.json clean_fold9 and mixed_snr_fold9 per-class thresholds + bootstrap stability
  val_metrics.json      metrics recomputed from val_preds.npz + locked thresholds
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results" / "runs"
RUN_FILES = ("config.yaml", "env_meta.json", "train_history.csv", "val_preds.npz",
             "thresholds_fold9.json", "val_metrics.json")
HISTORY_COLS = ("epoch", "train_loss", "val_loss", "val_macro_auroc", "val_clean_far95", "lr", "epoch_sec")
_GIT_FALLBACK = r"C:\Program Files\Git\cmd\git.exe"


def _git() -> str | None:
    exe = shutil.which("git")
    if exe:
        return exe
    return _GIT_FALLBACK if Path(_GIT_FALLBACK).exists() else None


BUNDLE_MANIFEST = ROOT / "BUNDLE_MANIFEST.json"


def bundle_git_info(root: Path = ROOT) -> dict | None:
    """Cloud bundle mode (D-51): no .git directory, but BUNDLE_MANIFEST.json from cloud/build_bundle.py.
    commit = the bundled commit; dirty = manifest built dirty, or any bundled file modified/deleted."""
    root = Path(root)
    man = root / "BUNDLE_MANIFEST.json"
    if (root / ".git").exists() or not man.exists():
        return None
    import hashlib
    m = json.loads(man.read_text(encoding="utf-8"))
    changed = [rel for rel, sha in m["files"].items()
               if not (root / rel).exists() or hashlib.sha256((root / rel).read_bytes()).hexdigest() != sha]
    return {"commit": m["commit"], "dirty": bool(m.get("dirty")) or bool(changed),
            "provenance": "bundle", "bundle_changed_files": changed[:20]}


def git_info() -> dict:
    b = bundle_git_info()
    if b is not None:
        return b
    exe = _git()
    if exe is None:
        return {"commit": "unknown", "dirty": None}
    try:
        commit = subprocess.run([exe, "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                timeout=15).stdout.strip()
        status = subprocess.run([exe, "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                                timeout=15).stdout
        return {"commit": commit or "unknown", "dirty": bool(status.strip())}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def make_exp_id(model: str, regime: str, loss: str, seed: int, smoke: bool = False, prefix: str | None = None,
                stamp: bool = True) -> str:
    base = f"{model}_{regime}_{loss}_s{seed}"
    if stamp:
        base += "_" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if smoke:
        return f"smoke_{base}"
    return f"{prefix}_{base}" if prefix else base


def run_dir(exp_id: str, root: Path | None = None) -> Path:
    d = (root or RUNS) / exp_id
    d.mkdir(parents=True, exist_ok=False)
    return d


def is_run_verified(d: Path) -> bool:
    """A run is verified when all 6 files exist, are non-empty and val_metrics.json parses with conditions."""
    d = Path(d)
    if not d.exists() or not all(check_run_complete(d).values()):
        return False
    try:
        return bool(read_json(d / "val_metrics.json").get("conditions"))
    except Exception:
        return False


def quarantine_incomplete(d: Path) -> Path:
    """Move an interrupted run directory aside (never delete) so it can be re-run cleanly."""
    dest = RUNS / "_incomplete" / f"{Path(d).name}__{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(d), str(dest))
    return dest


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) else f
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(_jsonable(obj), indent=2), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_config(d: Path, cfg: dict) -> None:
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def env_meta(seed: int, wall_s: float, peak_vram_gb: float | None, extra: dict | None = None) -> dict:
    import torch
    m = {
        **git_info(), "seed": seed, "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "wall_clock_s": round(wall_s, 2), "peak_vram_gb": None if peak_vram_gb is None else round(peak_vram_gb, 4),
        "platform": platform.platform(), "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        m.update(extra)
    return m


class HistoryWriter:
    def __init__(self, d: Path):
        self.path = d / "train_history.csv"
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(HISTORY_COLS)

    def append(self, row: dict) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row[c] for c in HISTORY_COLS])


def save_val_preds(d: Path, record_ids: np.ndarray, patient_ids: np.ndarray, targets: np.ndarray,
                   preds: dict[str, dict[str, np.ndarray]], subsets: dict[str, np.ndarray] | None = None,
                   filename: str = "val_preds.npz") -> None:
    """preds: {condition: {"probs": (N,C), "logits": (N,C)}}; all conditions share record order.
    subsets: optional boolean record masks, e.g. {"native_noisy": PTB-XL quality-flagged records}.
    filename: "val_preds.npz" (Fold 9) or "test_preds.npz" (Phase 6 Fold 10, same schema)."""
    subsets = subsets or {}
    arrays = {"record_ids": record_ids, "patient_ids": patient_ids, "targets": targets,
              "conditions": np.array(list(preds)), "subset_names": np.array(list(subsets), dtype=str)}
    for name, mask in subsets.items():
        arrays[f"mask__{name}"] = np.asarray(mask, dtype=bool)
    for cond, dct in preds.items():
        arrays[f"probs__{cond}"] = dct["probs"].astype(np.float32)
        arrays[f"logits__{cond}"] = dct["logits"].astype(np.float32)
    np.savez_compressed(d / filename, **arrays)


def load_val_preds(d: Path, filename: str = "val_preds.npz") -> dict:
    z = np.load(Path(d) / filename, allow_pickle=False)
    conds = [str(c) for c in z["conditions"]]
    subs = [str(s) for s in z["subset_names"]] if "subset_names" in z.files else []
    return {"record_ids": z["record_ids"], "patient_ids": z["patient_ids"], "targets": z["targets"],
            "preds": {c: {"probs": z[f"probs__{c}"], "logits": z[f"logits__{c}"]} for c in conds},
            "subsets": {s: z[f"mask__{s}"] for s in subs}}


def check_run_complete(d: Path) -> dict[str, bool]:
    return {f: (Path(d) / f).exists() and (Path(d) / f).stat().st_size > 0 for f in RUN_FILES}
