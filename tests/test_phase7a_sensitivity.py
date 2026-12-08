"""Phase 7A tests (D-61): warmup-sensitivity configs and run ids, deployment-profile and 500 Hz probe tables, and the
Fold-10 audit log staying byte-identical (no new Fold-10 access in Phase 7)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "logs" / "test_unlock_audit.log"
AUDIT_SHA256 = "318cb9536129f2bbbf197a376e63b52ce535c0faf93dca41061c8c044442e200"   # 1 line, commit 94a5d69
MODELS = ("resnet1d18", "tcn", "transformer1d", "bilstm", "s4d", "bimamba2")


def test_audit_log_byte_identical():
    assert hashlib.sha256(AUDIT.read_bytes()).hexdigest() == AUDIT_SHA256
    lines = AUDIT.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 and "commit=94a5d69ff510301d556d8a60160527dd5ead502d" in lines[0]


def _flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = v
    return out


@pytest.mark.parametrize("w", [5, 8])
def test_warmup_config_single_key_diff(w):
    from experiments.run_sensitivity import config_path, render
    src = _flat(yaml.safe_load((ROOT / "configs/tuned/transformer1d_noise_aware.yaml").read_text(encoding="utf-8-sig")))
    p = config_path(w)
    assert p.read_text(encoding="utf-8") == render(w)
    dst = _flat(yaml.safe_load(p.read_text(encoding="utf-8")))
    diff = {k for k in src.keys() | dst.keys() if src.get(k) != dst.get(k)}
    assert diff == {"optim.warmup_epochs"} and src["optim.warmup_epochs"] == 3 and dst["optim.warmup_epochs"] == w
    assert dst["optim.epochs"] == 40 and dst["experiment.regime"] == "noise_aware" and dst["model.name"] == "transformer1d"


def test_sensitivity_run_ids_outside_inventories():
    from experiments.eval_test_fold10 import inventory_ids
    from experiments.run_sensitivity import plan
    jobs = plan()
    ids = [j[0] for j in jobs]
    assert ids == [f"sensitivity_transformer_noise_aware_w{w}_s{s}" for w in (5, 8) for s in (42, 123, 456)]
    assert not set(ids) & set(inventory_ids())
    assert all(not i.startswith(("final_", "ablation_")) for i in ids)


def test_deployment_profile_complete():
    df = pd.read_csv(ROOT / "results/tables/phase7_deployment_profile.csv")
    assert list(df["model"]) == list(MODELS)
    for c in ("gpu_b1_median_ms", "gpu_b64_median_ms", "cpu_b1_median_ms", "gpu_b1_peak_vram_mb",
              "gpu_b64_peak_vram_mb", "ckpt_mb", "params", "train_median_epoch_s", "train_peak_vram_gb"):
        assert all(math.isfinite(v) and v > 0 for v in df[c]), c
    assert (df["gpu_b64_median_ms"] < df["gpu_b1_median_ms"]).all()      # batching amortises per-ECG cost
    from src.models.common import count_params
    from src.models.registry import build_model
    cfg = yaml.safe_load((ROOT / "results/runs/final_tcn_noise_aware_bce_s42/config.yaml").read_text(encoding="utf-8"))
    assert int(df.set_index("model").loc["tcn", "params"]) == count_params(build_model("tcn", **cfg["models"]["tcn"]))


def test_500hz_probe_table():
    df = pd.read_csv(ROOT / "results/tables/phase7_500hz_probe.csv")
    assert set(df["model"]) == {"resnet1d18", "bimamba2"} and set(df["L"]) == {1000, 5000}
    assert bool(df["records500_on_disk"].any()) == (ROOT / "data/raw/ptb-xl/records500").exists()
    ok = df[df["status"] == "ok"]
    assert ((ok["peak_vram_gb"] <= ok["dedicated_vram_gb"])).all()
    assert len(ok[(ok.model == "bimamba2") & (ok.L == 5000)]) == 1


def test_latest_sensitivity_run_round_trip():
    """Newest sensitivity_* run recomputes from its val_preds.npz (falls back to the newest final run)."""
    from src.utils import run_io
    from tests.test_phase2_engine import _latest, _round_trip
    runs = []
    for r in sorted(Path(run_io.RUNS).glob("sensitivity_*")) + sorted(Path(run_io.RUNS).glob("final_*")):
        if all(run_io.check_run_complete(r).values()):
            runs.append((r, yaml.safe_load((r / "config.yaml").read_text(encoding="utf-8"))))
    latest = _latest(runs, "sensitivity_") or _latest(runs, "final_")
    assert latest is not None
    print(f"sensitivity round trip on {latest[0].name}")
    _round_trip(*latest)
