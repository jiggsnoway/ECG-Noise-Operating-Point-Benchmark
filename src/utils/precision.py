"""Mixed-precision policy (Phase 4A, D-49): one explicit, recorded precision per run.

All Phase 3 runs used bf16 autocast (no GradScaler) on the RTX 4050 (SM 8.9). Native bf16 needs
compute capability >= 8.0 (Ampere and newer: A100, L4, RTX 30xx/40xx). Turing T4 (SM 7.5) and Pascal
P100 (SM 6.0) have no native bf16, so a cloud run there would silently change precision. Hence:

  requested   SM >= 8.0              SM 7.x                        SM < 7.0 / CPU
  ---------   --------------------   ---------------------------   ----------------
  bf16        bf16 autocast          ERROR (not native)            ERROR (CPU: fp32)
  auto        bf16 autocast          fp16 autocast + GradScaler     fp32
  fp16        fp16 + GradScaler      fp16 + GradScaler              ERROR (no tensor cores)
  fp32        no autocast            no autocast                   no autocast

`matches_protocol` is True only for bf16, the precision every Phase 3 baseline used. The cloud runner
refuses to train when it is False unless the deviation is acknowledged explicitly
(--accept-precision-deviation), and the resolved plan is written to config.yaml and env_meta.json.

The requested precision comes from the ECG_PRECISION environment variable (set by the cloud runner),
else cfg["precision"], else "bf16" - so local runs behave exactly as in Phase 3.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import asdict, dataclass

import torch

PRECISIONS = ("auto", "bf16", "fp16", "fp32")
PROTOCOL_PRECISION = "bf16"


class PrecisionError(RuntimeError):
    pass


@dataclass(frozen=True)
class PrecisionPlan:
    requested: str
    name: str                 # bf16 | fp16 | fp32
    device_type: str          # cuda | cpu
    capability: str | None    # e.g. "8.9"
    use_scaler: bool
    reason: str

    @property
    def amp_dtype(self):
        return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.name)

    @property
    def matches_protocol(self) -> bool:
        return self.name == PROTOCOL_PRECISION

    def autocast(self):
        """Autocast context for forward passes; a no-op for fp32 / CPU."""
        if self.device_type != "cuda" or self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.amp.autocast("cuda", dtype=self.amp_dtype)

    def make_scaler(self):
        return torch.amp.GradScaler("cuda") if self.use_scaler else None

    def as_dict(self) -> dict:
        d = asdict(self)
        d["matches_protocol"] = self.matches_protocol
        return d


def device_capability(device: torch.device | str | None = None) -> tuple[int, int] | None:
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability(dev)


def resolve_precision(requested: str | None = None, device: torch.device | str | None = None,
                      capability: tuple[int, int] | None = None) -> PrecisionPlan:
    """Resolve the requested precision against the device. `capability` may be given to test the logic
    without a GPU (e.g. (7, 5) for a T4)."""
    req = (requested or "bf16").lower()
    if req not in PRECISIONS:
        raise PrecisionError(f"unknown precision {requested!r}; choose from {PRECISIONS}")
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = capability if capability is not None else device_capability(dev)
    if dev.type != "cuda" and capability is None:
        if req in ("bf16", "fp16"):
            # Phase 3 code disabled autocast on CPU; keep that behaviour (CPU only used by unit tests).
            return PrecisionPlan(req, "fp32", "cpu", None, False, "CPU: autocast disabled (as in Phase 3)")
        return PrecisionPlan(req, "fp32", "cpu", None, False, "CPU: fp32")
    cap_s = f"{cap[0]}.{cap[1]}" if cap else None
    native_bf16 = cap is not None and cap >= (8, 0)
    tensor_fp16 = cap is not None and cap >= (7, 0)
    if req == "fp32":
        return PrecisionPlan(req, "fp32", "cuda", cap_s, False, "fp32 requested: autocast disabled")
    if req == "bf16":
        if not native_bf16:
            raise PrecisionError(f"bf16 requested but GPU compute capability {cap_s} < 8.0 has no native bf16 "
                                 "(T4/P100). Use an SM >= 8.0 GPU (L4, A100) or pass an explicit "
                                 "--precision fp16|fp32 together with --accept-precision-deviation.")
        return PrecisionPlan(req, "bf16", "cuda", cap_s, False, "native bf16 (protocol precision)")
    if req == "fp16":
        if not tensor_fp16:
            raise PrecisionError(f"fp16 requested but GPU compute capability {cap_s} < 7.0 has no fp16 tensor "
                                 "cores; use fp32.")
        return PrecisionPlan(req, "fp16", "cuda", cap_s, True, "fp16 autocast + GradScaler (explicit request)")
    # auto
    if native_bf16:
        return PrecisionPlan(req, "bf16", "cuda", cap_s, False, f"auto: SM {cap_s} >= 8.0 -> native bf16")
    if tensor_fp16:
        return PrecisionPlan(req, "fp16", "cuda", cap_s, True,
                             f"auto: SM {cap_s} < 8.0 (no native bf16) -> fp16 autocast + GradScaler "
                             "(DEVIATES from the bf16 protocol)")
    return PrecisionPlan(req, "fp32", "cuda", cap_s, False,
                         f"auto: SM {cap_s} < 7.0 (no tensor cores) -> fp32 (DEVIATES from the bf16 protocol)")


def plan_from_env(cfg: dict | None, device: torch.device | str | None = None) -> PrecisionPlan:
    req = os.environ.get("ECG_PRECISION") or (cfg or {}).get("precision") or PROTOCOL_PRECISION
    return resolve_precision(req, device)
