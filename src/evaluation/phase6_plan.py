"""Machine-readable Phase 6 preregistration (D-60). docs/decision_log.md D-60 is the prose version; the tests
check that the two agree on family sizes. Changing anything here after the Fold-10 unlock is a protocol
deviation that needs a new decision-log entry.

Arms are run-id stems; each arm = the 3 seed runs `<stem>_s{42,123,456}`.
Endpoint = (view, metric, policy):
  view    Fold-10 condition name as stored in test_preds.npz, optionally '@<subset>' (e.g. 'clean@native_noisy')
  metric  far95 / sens_at_thr (macro over MI, STTC, CD, HYP; thresholds frozen from thresholds_fold9.json)
          auroc / auprc / ece / cal_slope / cal_intercept / mean_prob (macro over all 5 classes)
  policy  threshold policy for far95 / sens_at_thr (clean_fold9 unless stated)

Fold-9 selections fixed BEFORE the unlock from val_metrics.json (3-seed means, clean_fold9 thresholds):
  H1 comparator = best noise-aware BASELINE (ResNet18-1D, TCN, 1D-Transformer, Bi-LSTM) by Fold-9 -6 dB
                  macro FAR@95 -> ResNet18-1D (0.563; Bi-LSTM 0.597, TCN 0.617, Transformer 0.627).
  H2 comparator = best clean-trained BASELINE by Fold-9 clean macro-AUROC -> TCN (0.9118; Bi-LSTM 0.9093,
                  ResNet18-1D 0.9056, Transformer 0.8969).
"""
from __future__ import annotations

SEEDS = (42, 123, 456)
MODELS = ("resnet1d18", "tcn", "transformer1d", "bilstm", "s4d", "bimamba2")
BASELINES = ("resnet1d18", "tcn", "transformer1d", "bilstm")
ALPHA = 0.05
NI_MARGIN = 0.01

H1_COMPARATOR = "resnet1d18"
H2_COMPARATOR = "tcn"


def core(model: str, regime: str) -> str:
    return f"final_{model}_{regime}_bce"


def abl(model: str, regime: str, tag: str) -> str:
    return f"ablation_{model}_{regime}_{tag}"


def ep(view: str, metric: str, policy: str = "clean_fold9") -> dict:
    return {"view": view, "metric": metric, "policy": policy}


PRIMARY = ep("mixed_-6dB", "far95")            # -6 dB combined NSTDB (bw+ma+em) macro FAR@95, clean_fold9
CO_PRIMARY = ep("mixed_-6dB", "auroc")
NATIVE_FAR = ep("clean@native_noisy", "far95")
CLEAN_FAR = ep("clean", "far95")
CLEAN_AUROC = ep("clean", "auroc")
SNR_AVG_FAR = ep("|".join(f"mixed_{s:+d}dB" for s in (-6, 0, 6, 12, 18, 24)), "far95")   # protocol H1 wording


def _c(cid, hyp, a, b, endpoint, test="two_sided", margin=0.0):
    return {"id": cid, "hypothesis": hyp, "a": a, "b": b, "endpoint": endpoint, "test": test, "margin": margin}


def confirmatory_families() -> dict[str, list[dict]]:
    bm_na = core("bimamba2", "noise_aware")
    fams = {
        # F1 / H1: architecture under matched noise-aware training (BiMamba-2 vs Fold-9-selected best baseline)
        "F1_H1_architecture": [
            _c("F1.1", "H1", bm_na, core(H1_COMPARATOR, "noise_aware"), PRIMARY),
            _c("F1.2", "H1", bm_na, core(H1_COMPARATOR, "noise_aware"), CO_PRIMARY),
            _c("F1.3", "H1", bm_na, core(H1_COMPARATOR, "noise_aware"), NATIVE_FAR),
            _c("F1.4", "H1", bm_na, core(H1_COMPARATOR, "noise_aware"), CLEAN_FAR),
        ],
        # F2 / H2: clean non-inferiority of noise-aware BiMamba-2 vs best clean-trained baseline (margin 0.01)
        "F2_H2_clean_noninferiority": [
            _c("F2.1", "H2", bm_na, core(H2_COMPARATOR, "clean"), CLEAN_AUROC, "noninferiority", NI_MARGIN),
        ],
        # F3 / H4: noise-aware vs clean-trained, same architecture, -6 dB FAR at clean-locked thresholds
        "F3_H4_threshold_transfer": [
            _c(f"F3.{i + 1}", "H4", core(m, "noise_aware"), core(m, "clean"), PRIMARY) for i, m in enumerate(MODELS)
        ],
        # F4 / H5: FA-asymmetric vs BCE (noise-aware), -6 dB FAR superiority + clean AUROC non-inferiority
        "F4_H5_loss": (
            [_c(f"F4.{i + 1}", "H5", abl(m, "noise_aware", "fa"), core(m, "noise_aware"), PRIMARY)
             for i, m in enumerate(("resnet1d18", "tcn", "bimamba2"))]
            + [_c(f"F4.{i + 4}", "H5", abl(m, "noise_aware", "fa"), core(m, "noise_aware"), CLEAN_AUROC,
                  "noninferiority", NI_MARGIN) for i, m in enumerate(("resnet1d18", "tcn", "bimamba2"))]
        ),
    }
    return fams


def exploratory_families() -> dict[str, list[dict]]:
    na = [core(m, "noise_aware") for m in MODELS]
    pairs = [(a, b) for i, a in enumerate(na) for b in na[i + 1:]]
    fams = {
        "X1_allpairs_na_far_m6": [_c(f"X1.{k + 1}", "explor", a, b, PRIMARY) for k, (a, b) in enumerate(pairs)],
        "X2_allpairs_na_auroc_m6": [_c(f"X2.{k + 1}", "explor", a, b, CO_PRIMARY) for k, (a, b) in enumerate(pairs)],
        "X3_h1_mixed_snr_policy": [
            _c("X3.1", "explor", core("bimamba2", "noise_aware"), core(H1_COMPARATOR, "noise_aware"),
               ep("mixed_-6dB", "far95", "mixed_snr_fold9"))],
        "X4_h1_snr_grid": [
            _c("X4.0", "explor", core("bimamba2", "noise_aware"), core(H1_COMPARATOR, "noise_aware"), SNR_AVG_FAR)
        ] + [
            _c(f"X4.{k + 1}", "explor", core("bimamba2", "noise_aware"), core(H1_COMPARATOR, "noise_aware"),
               ep(f"mixed_{s:+d}dB", "far95")) for k, s in enumerate((0, 6, 12, 18, 24))],
        "X5_bandpass_train_vs_inference_bp": [
            _c(f"X5.{k + 1}", "explor", abl(m, "clean", "bp"), core(m, "clean"),
               ep("mixed_-6dB_bp", "auroc")) for k, m in enumerate(("resnet1d18", "tcn"))],
        "X6_single_artifact_h1": [
            _c(f"X6.{k + 1}", "explor", core("bimamba2", "noise_aware"), core(H1_COMPARATOR, "noise_aware"),
               ep(f"{nt}_-6dB", "far95")) for k, nt in enumerate(("bw", "ma", "em"))],
    }
    return fams


def family_sizes(fams: dict) -> dict[str, int]:
    return {k: len(v) for k, v in fams.items() if not k.startswith("_")}


def arms_needed(fams: dict) -> set[str]:
    out = set()
    for k, v in fams.items():
        if k.startswith("_"):
            continue
        for c in v:
            out |= {c["a"], c["b"]}
    return out
