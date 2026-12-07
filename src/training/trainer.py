"""Reusable trainer: AdamW, linear warmup + cosine LR, grad clipping, bf16 autocast (no GradScaler),
early stopping on Fold 9 macro-AUROC, Fold 9 multi-condition evaluation, run-store output.

Precision (D-49): bf16 autocast by default, exactly as in Phase 3. A different precision is only used when
requested explicitly (ECG_PRECISION env var set by the cloud runner, or cfg["precision"]); fp16 adds a
GradScaler. The resolved plan is recorded in config.yaml (resolved.precision) and env_meta.json.
SSM backend (D-52): BiMamba-2 takes ECG_SSM_BACKEND / cfg models.bimamba2.ssm_backend (default pytorch).

Fold 10 is never touched here (the dataset raises SealedTestError for split="test").
"""
from __future__ import annotations

import copy
import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import PTBXLNoiseDataset, worker_init_fn
from src.data.noise_injector import SNR_GRID_DB, NoiseBank
from src.data.ptbxl import (PROCESSED, LazyMemmap, load_metadata, load_scp_statements, quality_flags,
                            superclass_labels)
from src.evaluation.metrics import auroc, fpr_sens_at
from src.evaluation.report import build_thresholds, build_val_metrics
from src.evaluation.thresholding import threshold_at_sensitivity
from src.models.common import count_params
from src.models.registry import build_model
from src.utils.precision import plan_from_env
from src.utils.run_io import HistoryWriter, env_meta, save_val_preds, write_config, write_json
from src.utils.seed import seed_everything

from .losses import build_loss
from .schedule import EarlyStopper, LRController


def snr_tag(s: float) -> str:
    return f"mixed_{int(s):+d}dB"


HPO_MAX_EPOCHS = 15


def gpu_temperature_c() -> float | None:
    """Current GPU temperature via nvidia-smi (None if unavailable)."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return float(out[0]) if out else None
    except Exception:
        return None


def shutdown_loader(dl: DataLoader | None) -> None:
    """Explicitly stop persistent DataLoader workers (and the pin-memory thread) before interpreter
    exit, instead of relying on __del__ ordering during shutdown."""
    if dl is None:
        return
    it = getattr(dl, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        it._shutdown_workers()
    dl._iterator = None


class Trainer:
    def __init__(self, cfg: dict, out_dir: Path, epoch_callback=None):
        """epoch_callback(epoch, selection_macro_auroc) is called after every epoch (HPO pruning hook;
        it may raise to abort the run - loaders are still shut down)."""
        self.cfg = cfg
        self.out = Path(out_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = int(cfg["experiment"]["seed"])
        self.regime = cfg["experiment"]["regime"]
        self.hpo_trial = bool(cfg.get("hpo_trial", False))
        if self.hpo_trial:  # D-31: fast non-deterministic cuDNN, <= 15 epochs, no final eval
            cfg["deterministic"] = False
            cfg["save_checkpoint"] = False
            cfg["optim"]["epochs"] = min(int(cfg["optim"]["epochs"]), HPO_MAX_EPOCHS)
            cfg["optim"]["scheduler"] = "cosine"   # D-38: cosine anneals fully inside the 15-epoch trial
        self.gen = seed_everything(self.seed, cfg.get("deterministic", True))
        self.precision = plan_from_env(cfg, self.device)
        self.train_dl: DataLoader | None = None
        self.epoch_callback = epoch_callback
        self.gpu_temps: list[float] = []

    # ------------------------------------------------------------------ data
    def _load_common(self):
        self.meta = load_metadata()
        self.labels = superclass_labels(self.meta, load_scp_statements())
        cache = PROCESSED / "ptbxl_100hz.npy"
        self.signals = LazyMemmap(cache)
        self.sig_ids = pd.read_csv(cache.with_suffix(".index.csv"))["ecg_id"].values
        self.bank = NoiseBank.load()

    def _val_ds(self, noise_type=None, snr=None, bandpass=False) -> PTBXLNoiseDataset:
        n = self.cfg["noise"]
        return PTBXLNoiseDataset(self.signals, self.sig_ids, self.meta, self.labels, "val",
                                 self.bank if noise_type else None, noise_type, snr,
                                 rho=n.get("rho", 0.0), base_seed=n.get("base_seed", 0), bandpass=bandpass)

    @staticmethod
    def _materialise(ds: PTBXLNoiseDataset) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = zip(*(ds[i] for i in range(len(ds))))
        return torch.stack(xs), torch.stack(ys)

    def build_data(self):
        self._load_common()
        c, n = self.cfg, self.cfg["noise"]
        noise_aware = self.regime == "noise_aware"
        # bandpass_train (Phase 5A-2, D-58): the same 0.5-40 Hz zero-phase filter on the training folds AND on the
        # per-epoch Fold-9 selection sets, so early stopping / LR plateau see the matched pipeline
        self.bandpass_train = bool(c["data"].get("bandpass_train", False))
        train_ds = PTBXLNoiseDataset(
            self.signals, self.sig_ids, self.meta, self.labels, "train",
            self.bank if noise_aware else None,
            train_noise_prob=n["train_noise_prob"] if noise_aware else 0.0,
            train_noise_types=tuple(n["train_types"]), train_snr_range=tuple(n["train_snr_range"]),
            rho=n.get("rho", 0.0), base_seed=self.seed, bandpass=self.bandpass_train)
        w = int(c["data"]["num_workers"])
        self.train_dl = DataLoader(
            train_ds, batch_size=int(c["data"]["batch_size"]), shuffle=True, drop_last=True,
            num_workers=w, pin_memory=self.device.type == "cuda", persistent_workers=w > 0,
            worker_init_fn=worker_init_fn if w > 0 else None, generator=self.gen)
        # fixed per-epoch validation sets (deterministic noise -> materialise once)
        v_clean = self._val_ds(bandpass=self.bandpass_train)
        v_mixed = self._val_ds("mixed", "cycle", bandpass=self.bandpass_train)
        self.val_ids, self.val_pids = v_clean.ids, v_clean.patient_ids
        self.val_native_noisy = quality_flags(self.meta).loc[self.val_ids, "any_quality_flag"].values.astype(bool)
        self.val_sets = {"clean": self._materialise(v_clean), "mixed_snr": self._materialise(v_mixed)}
        self.selection = "mixed_snr" if noise_aware else "clean"
        self.n_train = len(train_ds)

    # ------------------------------------------------------------------ model / optim
    def build_model(self):
        name = self.cfg["model"]["name"]
        kw = dict(self.cfg["models"].get(name, {}))
        if name == "bimamba2":
            kw["ssm_backend"] = os.environ.get("ECG_SSM_BACKEND") or kw.get("ssm_backend", "pytorch")
        self.model = build_model(name, **kw).to(self.device)
        self.ssm_backend = getattr(self.model, "resolved_backend", None)
        o = self.cfg["optim"]
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
        steps_per_epoch = len(self.train_dl)
        if self.cfg["data"].get("max_train_batches"):
            steps_per_epoch = min(steps_per_epoch, int(self.cfg["data"]["max_train_batches"]))
        self.steps_per_epoch = steps_per_epoch
        self.lr_ctl = LRController(self.opt, o, steps_per_epoch)
        lname = self.cfg["experiment"]["loss"]
        self.loss_fn = build_loss(lname, self.cfg.get("loss_params", {}).get(lname, {}))
        self.n_params = count_params(self.model)

    # ------------------------------------------------------------------ eval helpers
    @torch.no_grad()
    def predict(self, x: torch.Tensor, batch: int = 256) -> np.ndarray:
        self.model.eval()
        outs = []
        for i in range(0, len(x), batch):
            xb = x[i:i + batch].to(self.device, non_blocking=True)
            with self.precision.autocast():
                outs.append(self.model(xb).float().cpu())
        return torch.cat(outs).numpy()

    def _val_epoch(self) -> dict:
        res = {}
        for name, (x, y) in self.val_sets.items():
            logits = self.predict(x)
            yt = y.numpy()
            p = 1 / (1 + np.exp(-logits))
            loss = float(self.loss_fn(torch.from_numpy(logits), torch.from_numpy(yt)))
            aucs = [auroc(yt[:, j].astype(int), p[:, j]) for j in range(yt.shape[1])]
            res[name] = {"loss": loss, "macro_auroc": float(np.nanmean(aucs)), "probs": p, "y": yt}
        # in-sample clean FAR@95 (diagnostic; pathological classes only)
        pc, yc = res["clean"]["probs"], res["clean"]["y"]
        fars = []
        for j in range(1, yc.shape[1]):
            thr = threshold_at_sensitivity(yc[:, j], pc[:, j])
            fars.append(fpr_sens_at(yc[:, j].astype(int), pc[:, j], thr)[0])
        res["clean_far95"] = float(np.mean(fars))
        return res

    # ------------------------------------------------------------------ training
    def fit(self) -> dict:
        o, es = self.cfg["optim"], self.cfg["early_stopping"]
        hist = HistoryWriter(self.out)
        stopper = EarlyStopper(int(es["patience"]))
        best_state = None
        clip = float(o.get("grad_clip", 1.0))
        max_b = self.cfg["data"].get("max_train_batches")
        torch.cuda.reset_peak_memory_stats() if self.device.type == "cuda" else None
        scaler = self.precision.make_scaler()   # None for bf16/fp32 (Phase 3 path unchanged)
        for epoch in range(1, int(o["epochs"]) + 1):
            t0 = time.perf_counter()
            self.model.train()
            tot, nb = 0.0, 0
            for xb, yb in self.train_dl:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                with self.precision.autocast():
                    logits = self.model(xb)
                loss = self.loss_fn(logits.float(), yb)
                self.opt.zero_grad(set_to_none=True)
                if scaler is None:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                    self.opt.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                    scaler.step(self.opt)
                    scaler.update()
                self.lr_ctl.on_step()
                tot += float(loss.detach()); nb += 1
                if max_b and nb >= int(max_b):
                    break
            train_sec = time.perf_counter() - t0
            lr_epoch = self.lr_ctl.lr   # LR in effect at the end of this epoch's training steps
            v = self._val_epoch()
            sel = v[self.selection]
            row = {"epoch": epoch, "train_loss": round(tot / nb, 6), "val_loss": round(sel["loss"], 6),
                   "val_macro_auroc": round(sel["macro_auroc"], 6), "val_clean_far95": round(v["clean_far95"], 6),
                   "lr": lr_epoch, "epoch_sec": round(time.perf_counter() - t0, 2)}
            hist.append(row)
            temp = gpu_temperature_c()
            if temp is not None:
                self.gpu_temps.append(temp)
            print(f"epoch {epoch}: train_loss {row['train_loss']:.4f} val_auroc[{self.selection}] "
                  f"{row['val_macro_auroc']:.4f} clean_far95 {row['val_clean_far95']:.4f} "
                  f"train {train_sec:.1f}s total {row['epoch_sec']:.1f}s", flush=True)
            if self.epoch_callback is not None:
                self.epoch_callback(epoch, sel["macro_auroc"])
            improved, stop = stopper.update(epoch, sel["macro_auroc"])
            if improved:
                best_state = copy.deepcopy({k: t.detach().cpu() for k, t in self.model.state_dict().items()})
            n_red = len(self.lr_ctl.reductions)
            self.lr_ctl.on_epoch_end(epoch, sel["macro_auroc"])
            if len(self.lr_ctl.reductions) > n_red:
                print(f"  lr reduced -> {self.lr_ctl.lr:.3g} after epoch {epoch}", flush=True)
            if stop:
                print(f"early stop at epoch {epoch} (best {stopper.best_epoch})", flush=True)
                break
        best, best_epoch = stopper.best, stopper.best_epoch
        self.model.load_state_dict(best_state)
        if self.cfg.get("save_checkpoint", True):
            torch.save(best_state, self.out / "best.pt")
        self.peak_vram = torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else None
        return {"best_epoch": best_epoch, "best_val_macro_auroc": float(best), "epochs_run": epoch,
                "scheduler": self.lr_ctl.kind, "lr_reduction_epochs": list(self.lr_ctl.reductions),
                "final_lr": self.lr_ctl.lr, "stopped_early": bool(stop)}

    # ------------------------------------------------------------------ final Fold 9 evaluation
    def _cond_data(self, name: str, nt, snr, bp: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold-9 inputs for one evaluation condition. A cached selection set is reused only when its filtering
        matches the condition: the cache holds the unfiltered sets by default and the band-passed sets when
        bandpass_train is on (then 'clean_bp' reuses the cached 'clean' set and unfiltered 'clean' is rebuilt)."""
        cached = name[:-3] if bp and name.endswith("_bp") else name
        if cached in self.val_sets and bool(bp) == self.bandpass_train:
            return self.val_sets[cached]
        return self._materialise(self._val_ds(nt, snr, bp))

    def evaluate_fold9(self) -> dict:
        ev = self.cfg["eval"]
        conds: dict[str, tuple] = {"clean": (None, None, False), "mixed_snr": ("mixed", "cycle", False)}
        for s in ev["snr_grid"]:
            conds[snr_tag(s)] = ("mixed", float(s), False)
        for base in ev.get("bandpass_conditions", []):
            nt, snr, _ = conds[base]
            conds[f"{base}_bp"] = (nt, snr, True)
        preds, timings = {}, {}
        y_ref = None
        for name, (nt, snr, bp) in conds.items():
            t0 = time.perf_counter()
            x, y = self._cond_data(name, nt, snr, bp)
            logits = self.predict(x)
            preds[name] = {"logits": logits, "probs": 1 / (1 + np.exp(-logits))}
            y_ref = y.numpy() if y_ref is None else y_ref
            assert np.array_equal(y_ref, y.numpy())
            timings[name] = round(time.perf_counter() - t0, 2)
        save_val_preds(self.out, self.val_ids, self.val_pids, y_ref, preds,
                       subsets={"native_noisy": self.val_native_noisy})
        from src.utils.run_io import load_val_preds
        vp = load_val_preds(self.out)  # metrics are computed from the stored file (single source of truth)
        n_boot, bseed = int(ev.get("n_boot", 1000)), int(ev.get("bootstrap_seed", 0))
        thr = build_thresholds(vp, n_boot=n_boot, seed=bseed)
        write_json(self.out / "thresholds_fold9.json", thr)
        vm = build_val_metrics(vp, thr, n_boot=n_boot, seed=bseed,
                               ci_conditions=tuple(ev.get("ci_conditions", ["clean", "mixed_snr"])),
                               subset_conditions=tuple(ev.get("subset_conditions", ["clean"])))
        write_json(self.out / "val_metrics.json", vm)
        return {"eval_seconds": timings}

    # ------------------------------------------------------------------ orchestration
    def run(self) -> dict:
        t0 = time.perf_counter()
        try:
            self.build_data()
            self.build_model()
            self.cfg.setdefault("resolved", {})
            self.cfg["resolved"].update({"n_params": self.n_params, "n_train_records": self.n_train,
                                         "n_val_records": int(len(self.val_ids)),
                                         "steps_per_epoch": self.steps_per_epoch,
                                         "selection_condition": self.selection,
                                         "precision": self.precision.as_dict(),
                                         "ssm_backend": self.ssm_backend})
            write_config(self.out, self.cfg)
            fit = self.fit()
        finally:
            shutdown_loader(self.train_dl)
            self.train_dl = None
            gc.collect()
        thermal = {"gpu_temp_max_c": max(self.gpu_temps) if self.gpu_temps else None,
                   "gpu_temp_mean_c": float(np.mean(self.gpu_temps)) if self.gpu_temps else None}
        if self.hpo_trial:
            wall = time.perf_counter() - t0
            res = {**fit, "wall_s": round(wall, 2), "peak_vram_gb": self.peak_vram, **thermal, "hpo_trial": True}
            write_json(self.out / "hpo_result.json", res)
            return res
        ev = self.evaluate_fold9()
        wall = time.perf_counter() - t0
        runtime = {"precision": self.precision.name, "precision_plan": self.precision.as_dict(),
                   "ssm_backend": self.ssm_backend,
                   "gpu_capability": self.precision.capability}
        write_json(self.out / "env_meta.json", env_meta(self.seed, wall, self.peak_vram,
                                                        {**fit, **ev, **thermal, **runtime}))
        return {**fit, "wall_s": wall, "peak_vram_gb": self.peak_vram, **thermal}
