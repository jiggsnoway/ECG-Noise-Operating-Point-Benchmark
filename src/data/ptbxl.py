"""PTB-XL metadata, superclass labels and the cached 100 Hz signal array."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PTBXL_DIR = ROOT / "data" / "raw" / "ptb-xl"
PROCESSED = ROOT / "data" / "processed"

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
# Canonical lead order used everywhere in this project.
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
QUALITY_COLS = ["static_noise", "burst_noise", "baseline_drift", "electrodes_problems"]

TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLDS = (9,)
TEST_FOLDS = (10,)
SPLIT_FOLDS = {"train": TRAIN_FOLDS, "val": VAL_FOLDS, "test": TEST_FOLDS}


def load_metadata(ptbxl_dir: Path = PTBXL_DIR) -> pd.DataFrame:
    df = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    return df


def load_scp_statements(ptbxl_dir: Path = PTBXL_DIR) -> pd.DataFrame:
    return pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)


def superclass_labels(df: pd.DataFrame, scp: pd.DataFrame) -> pd.DataFrame:
    """Multi-hot superclass labels.

    Rule (matches the aggregation in PhysioNet's example_physionet.py and the
    Strodthoff et al. 2021 benchmark code): every SCP statement in `scp_codes` that is
    a diagnostic statement (scp_statements.diagnostic == 1) contributes its
    `diagnostic_class`, regardless of the likelihood value.
    """
    diag = scp[scp["diagnostic"] == 1]
    code_to_class = diag["diagnostic_class"].to_dict()
    y = np.zeros((len(df), len(SUPERCLASSES)), dtype=np.int8)
    col = {c: i for i, c in enumerate(SUPERCLASSES)}
    for r, codes in enumerate(df["scp_codes"].values):
        for code in codes:
            cls = code_to_class.get(code)
            if isinstance(cls, str) and cls in col:
                y[r, col[cls]] = 1
    return pd.DataFrame(y, index=df.index, columns=SUPERCLASSES)


def quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Boolean flag per quality column.

    Encoding (verified in Phase 1): free-text lists of affected leads, partly German, e.g.
    " , I-V1,  ", "alles" (= all leads), "Kontaktprobleme aVL ???". A record is flagged when the
    field is present and contains anything other than commas / whitespace.
    """
    out = {}
    for c in QUALITY_COLS:
        s = df[c]
        txt = s.astype(str)
        out[c] = s.notna() & ~txt.str.fullmatch(r"[\s,]*") & (txt.str.lower() != "nan")
    flags = pd.DataFrame(out, index=df.index)
    flags["any_quality_flag"] = flags.any(axis=1)
    return flags


def build_signal_cache(df: pd.DataFrame, ptbxl_dir: Path = PTBXL_DIR, out: Path | None = None) -> Path:
    """Read all records100 files into one float32 array (N, 12, 1000) in mV, canonical lead order."""
    import wfdb
    from tqdm import tqdm

    out = out or PROCESSED / "ptbxl_100hz.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(len(df), 12, 1000))
    for i, fn in enumerate(tqdm(df["filename_lr"].values, desc="records100")):
        rec = wfdb.rdrecord(str(ptbxl_dir / fn))
        names = [n.upper() for n in rec.sig_name]
        idx = [names.index(l.upper()) for l in LEADS]
        units = [u.lower() for u in rec.units]
        sig = rec.p_signal[:, idx].astype(np.float32)
        scale = np.array([1e-3 if units[j] in ("uv", "µv") else 1.0 for j in idx], dtype=np.float32)
        sig = sig * scale
        if sig.shape[0] != 1000:
            raise ValueError(f"{fn}: expected 1000 samples, got {sig.shape[0]}")
        arr[i] = np.nan_to_num(sig.T)
    arr.flush()
    pd.Series(df.index.values, name="ecg_id").to_csv(out.with_suffix(".index.csv"), index=False)
    return out


class LazyMemmap:
    """Array-like wrapper that pickles as a path (cheap to send to DataLoader workers on Windows)
    and opens the .npy memmap on first access in each process."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._arr = None

    def _a(self) -> np.ndarray:
        if self._arr is None:
            self._arr = np.load(self.path, mmap_mode="r")
        return self._arr

    def __getitem__(self, i):
        return self._a()[i]

    def __len__(self) -> int:
        return len(self._a())

    @property
    def shape(self):
        return self._a().shape

    def __getstate__(self):
        return {"path": self.path}

    def __setstate__(self, s):
        self.path, self._arr = s["path"], None


def load_signal_cache(path: Path | None = None, mmap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    path = path or PROCESSED / "ptbxl_100hz.npy"
    x = np.load(path, mmap_mode="r" if mmap else None)
    ids = pd.read_csv(path.with_suffix(".index.csv"))["ecg_id"].values
    return x, ids
