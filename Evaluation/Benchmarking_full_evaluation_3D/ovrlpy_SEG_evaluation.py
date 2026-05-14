#!/usr/bin/env python3
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import ovrlpy

# -------------------------
# CONFIG (UPDATE THESE PATHS)
# -------------------------
# RAW transcripts (master)
# RAW_TX_PATH = "../HumanProstateCancerPatient1_detected_transcripts.csv"
# RAW_TX_PATH = "../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate1_detected_transcripts_S1R1.csv"
# RAW_TX_PATH = "../HumanLungCancerPatient1_detected_transcripts.csv"
# RAW_TX_PATH = "../HumanColonCancerPatient1_detected_transcripts.csv"
# RAW_TX_PATH = "../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate2_detected_transcripts_S1R2.csv"
# RAW_TX_PATH = "../datasets_mouse_brain_map_BrainReceptorShowcase_Slice1_Replicate3_detected_transcripts_S1R3.csv"
# RAW_TX_PATH = "../HumanProstateCancerPatient2_detected_transcripts.csv"
RAW_TX_PATH = "../HumanLiverCancerPatient1_detected_transcripts.csv"

# A) Our pipeline (tile->merge->global assignments)
SEG_A_GLOBAL_ASSIGN_PATH = "../downstream_task1/scale_cellseg/output_liver_dataset/transcript_assignments_global.filtered.parquet"

# B) Baysor pipeline global assignments
SEG_B_GLOBAL_ASSIGN_PATH = "../downstream_task1/scale_baysor/output_baysor_liver_dataset/transcript_assignments_global.parquet"

# C) Proseg pipeline global assignments
# (set this to your Proseg build_global_assignments output parquet)
SEG_C_GLOBAL_ASSIGN_PATH = "../downstream_task1/scale_proseg/output_proseg_liver_dataset/transcript_assignments_global.parquet"

OUT_DIR = "../downstream_task1/EVALUATION"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
# ovrlpy params
# -------------------------
GRIDSIZE = 1
MIN_TRANSCRIPTS_PSEUDOCELLS = 20
KDE_BW = 2.5
N_PCA = 30
N_WORKERS = 8

# optional: filter out very low signal AFTER sampling (set to None to disable)
MIN_SIGNAL = None  # e.g. 0.10 or None

# comparison settings
POOLED_BAD_QUANTILE = 0.15    # "worst 15%" cutoff computed on pooled A+B+C (fair)
MIN_TX_FOR_FAIR = 50          # for "large cell" subset comparisons

# Keying tolerance: use rounding to join transcripts between RAW and ASSIGNMENTS
# If you see low join rate, try KEY_DECIMALS=2.
KEY_DECIMALS = 3


# -------------------------
# Helper utilities
# -------------------------
def _col_as_series(df: pd.DataFrame, name: str) -> pd.Series:
    """Return df[name] as a Series even if name is duplicated (then take the first)."""
    obj = df[name]
    if isinstance(obj, pd.DataFrame):
        return obj.iloc[:, 0]
    return obj


def make_tx_key(df: pd.DataFrame, *, x="x", y="y", z="z", gene="gene", decimals=3) -> pd.Series:
    xr = pd.to_numeric(_col_as_series(df, x), errors="coerce").round(decimals).astype("float64")
    yr = pd.to_numeric(_col_as_series(df, y), errors="coerce").round(decimals).astype("float64")
    zr = pd.to_numeric(_col_as_series(df, z), errors="coerce").round(decimals).astype("float64")
    g  = _col_as_series(df, gene).astype(str)
#
    # Format floats deterministically to avoid scientific notation issues
    fx = xr.map(lambda v: f"{v:.{decimals}f}")
    fy = yr.map(lambda v: f"{v:.{decimals}f}")
    fz = zr.map(lambda v: f"{v:.{decimals}f}")
#
    return g.str.cat(fx, sep="|").str.cat(fy, sep="|").str.cat(fz, sep="|")


def load_raw_transcripts(raw_path: str) -> pd.DataFrame:
    tx = pd.read_csv(raw_path, low_memory=False)
#
    # Prefer global coordinates if available; otherwise fall back to x/y/z
    if "global_x" in tx.columns:
        tx["x"] = _col_as_series(tx, "global_x")
    elif "x" not in tx.columns:
        raise ValueError("RAW transcripts missing x/global_x")
#
    if "global_y" in tx.columns:
        tx["y"] = _col_as_series(tx, "global_y")
    elif "y" not in tx.columns:
        raise ValueError("RAW transcripts missing y/global_y")
#
    if "global_z" in tx.columns:
        tx["z"] = _col_as_series(tx, "global_z")
    elif "z" not in tx.columns:
        raise ValueError("RAW transcripts missing z/global_z")
#
    if "gene" not in tx.columns:
        raise ValueError(f"RAW transcripts missing 'gene'. Columns={list(tx.columns)}")
#
    # Ensure the columns we're going to use are 1D Series
    tx["x"] = pd.to_numeric(_col_as_series(tx, "x"), errors="raise").astype("float32")
    tx["y"] = pd.to_numeric(_col_as_series(tx, "y"), errors="raise").astype("float32")
    tx["z"] = pd.to_numeric(_col_as_series(tx, "z"), errors="raise").astype("float32")
    tx["gene"] = _col_as_series(tx, "gene").astype(str)
#
    # Build join key
    tx["tx_key"] = make_tx_key(tx, decimals=KEY_DECIMALS)
    return tx


def load_global_assignments(parquet_path: str, *, cell_col="global_cell_id") -> pd.DataFrame:
    """
    Loads transcript assignments produced by tile pipelines:
    expected columns include x,y,z,gene and global_cell_id.
    """
    cols_needed = ["x", "y", "z", "gene", cell_col]
    df = pd.read_parquet(parquet_path)
#
    miss = set(cols_needed) - set(df.columns)
    if miss:
        raise ValueError(f"{parquet_path} missing columns {miss}. Columns={list(df.columns)}")
#
    df = df[cols_needed].copy()
    df["x"] = pd.to_numeric(df["x"], errors="coerce").astype("float32")
    df["y"] = pd.to_numeric(df["y"], errors="coerce").astype("float32")
    df["z"] = pd.to_numeric(df["z"], errors="coerce").astype("float32")
    df["gene"] = df["gene"].astype(str)
#
    df[cell_col] = pd.to_numeric(df[cell_col], errors="coerce").astype("Int64")
    df = df.dropna(subset=[cell_col]).copy()
    df[cell_col] = df[cell_col].astype(np.int64)
#
    # Remove background/unassigned if used
    df = df[df[cell_col] > 0].copy()
#
    df["tx_key"] = make_tx_key(df, decimals=KEY_DECIMALS)
#
    # Keep only needed cols for merge
    return df[["tx_key", cell_col]]


def per_cell_metrics(
    tx_base: pd.DataFrame,
    assign: pd.DataFrame,
    name: str,
    *,
    key_col="tx_key",
    cell_col="global_cell_id",
) -> pd.DataFrame:
    """
    tx_base: must contain [tx_key, gene, vsi, signal]
    assign : must contain [tx_key, global_cell_id]
    """
    merged = tx_base.merge(assign, on=key_col, how="inner")
#
    if len(merged) == 0:
        # Return empty but well-formed frame (prevents downstream crashes)
        return pd.DataFrame(
            columns=[cell_col, "mean_vsi", "median_vsi", "mean_signal", "n_transcripts", "n_genes", "segmentation"]
        )
#
    cm = (merged.groupby(cell_col, as_index=False)
                .agg(mean_vsi=("vsi", "mean"),
                     median_vsi=("vsi", "median"),
                     mean_signal=("signal", "mean"),
                     n_transcripts=("gene", "size"),
                     n_genes=("gene", "nunique")))
    cm["segmentation"] = name
    return cm


def summarize(cm: pd.DataFrame, name: str, thr: float) -> dict:
    cm = cm.copy()
    if len(cm) == 0 or not np.isfinite(thr):
        return {
            "segmentation": name,
            "n_cells": int(len(cm)),
            f"pooled_thr(q={POOLED_BAD_QUANTILE:.2f})": float(thr) if np.isfinite(thr) else np.nan,
            "low_integrity_frac": np.nan,
            "median_mean_vsi": np.nan,
            "tx_weighted_mean_vsi": np.nan,
            f"median_mean_vsi_nTx>={MIN_TX_FOR_FAIR}": np.nan,
            f"n_cells_nTx>={MIN_TX_FOR_FAIR}": 0,
        }
#
    cm["low_integrity"] = cm["mean_vsi"] < thr
    tx_weighted = (cm["mean_vsi"] * cm["n_transcripts"]).sum() / max(cm["n_transcripts"].sum(), 1)
    big = cm[cm["n_transcripts"] >= MIN_TX_FOR_FAIR]
#
    return {
        "segmentation": name,
        "n_cells": int(len(cm)),
        f"pooled_thr(q={POOLED_BAD_QUANTILE:.2f})": float(thr),
        "low_integrity_frac": float(cm["low_integrity"].mean()),
        "median_mean_vsi": float(cm["mean_vsi"].median()),
        "tx_weighted_mean_vsi": float(tx_weighted),
        f"median_mean_vsi_nTx>={MIN_TX_FOR_FAIR}": float(big["mean_vsi"].median()) if len(big) else np.nan,
        f"n_cells_nTx>={MIN_TX_FOR_FAIR}": int(len(big)),
    }


def join_rate(tx_base: pd.DataFrame, assign: pd.DataFrame, label: str) -> float:
    n_tx = len(tx_base)
    n_hit = int(tx_base["tx_key"].isin(assign["tx_key"]).sum())
    pct = 100.0 * n_hit / max(n_tx, 1)
    print(f"[JOIN] {label}: matched {n_hit}/{n_tx} transcripts ({pct:.2f}%)")
    return pct


# -------------------------
# 1) Load MASTER transcripts and build tx_key
# -------------------------
tx0 = load_raw_transcripts(RAW_TX_PATH)

# ovrlpy needs (gene,x,y,z)
tx_for_ovrlp = tx0[["gene", "x", "y", "z"]].copy()

# -------------------------
# 2) Run ovrlpy ONCE on master transcripts (segmentation-free)
# -------------------------
dataset = ovrlpy.Ovrlp(
    tx_for_ovrlp,
    KDE_bandwidth=KDE_BW,
    n_components=N_PCA,
    n_workers=N_WORKERS,
)

dataset.analyse(gridsize=GRIDSIZE, min_transcripts=MIN_TRANSCRIPTS_PSEUDOCELLS, fit_umap=False)

integrity = dataset.integrity_map
signal = dataset.signal_map
x0_origin, y0_origin = dataset.origin
gs = dataset.gridsize

print("VSI map shape:", integrity.shape, "origin:", (x0_origin, y0_origin), "gridsize:", gs)

# -------------------------
# 3) Sample VSI + signal PER TRANSCRIPT from master transcripts (once)
# -------------------------
x = tx0["x"].to_numpy()
y = tx0["y"].to_numpy()

col = np.floor((x - x0_origin) / gs).astype(int)
row = np.floor((y - y0_origin) / gs).astype(int)

H, W = integrity.shape
in_bounds = (row >= 0) & (row < H) & (col >= 0) & (col < W)

tx_base = tx0.loc[in_bounds, ["tx_key", "gene"]].copy()
tx_base["vsi"] = integrity[row[in_bounds], col[in_bounds]]
tx_base["signal"] = signal[row[in_bounds], col[in_bounds]]

if MIN_SIGNAL is not None:
    tx_base = tx_base.loc[tx_base["signal"] >= float(MIN_SIGNAL)].copy()

master_with_vsi_path = os.path.join(OUT_DIR, "transcripts_master_with_vsi.parquet")
tx_base.to_parquet(master_with_vsi_path, index=False)
print("Saved:", master_with_vsi_path)

# -------------------------
# 4) Load segmentation A, B, C (GLOBAL) assignments
# -------------------------
assignA = load_global_assignments(SEG_A_GLOBAL_ASSIGN_PATH, cell_col="global_cell_id")
assignB = load_global_assignments(SEG_B_GLOBAL_ASSIGN_PATH, cell_col="global_cell_id")
assignC = load_global_assignments(SEG_C_GLOBAL_ASSIGN_PATH, cell_col="global_cell_id")

# Report join coverage (important sanity check)
jrA = join_rate(tx_base, assignA, "A_model")
jrB = join_rate(tx_base, assignB, "B_baysor")
jrC = join_rate(tx_base, assignC, "C_proseg")

join_report = pd.DataFrame([
    {"segmentation": "A_model", "join_rate_pct": jrA},
    {"segmentation": "B_baysor", "join_rate_pct": jrB},
    {"segmentation": "C_proseg", "join_rate_pct": jrC},
])
join_report_path = os.path.join(OUT_DIR, "join_rates.csv")
join_report.to_csv(join_report_path, index=False)
print("Saved:", join_report_path)

# -------------------------
# 5) Compute per-cell metrics for all 3 on SAME VSI map
# -------------------------
cmA = per_cell_metrics(tx_base, assignA, "A_model",  key_col="tx_key", cell_col="global_cell_id")
cmB = per_cell_metrics(tx_base, assignB, "B_baysor", key_col="tx_key", cell_col="global_cell_id")
cmC = per_cell_metrics(tx_base, assignC, "C_proseg", key_col="tx_key", cell_col="global_cell_id")

cmA_path = os.path.join(OUT_DIR, "cell_metrics_A_model.csv")
cmB_path = os.path.join(OUT_DIR, "cell_metrics_B_baysor.csv")
cmC_path = os.path.join(OUT_DIR, "cell_metrics_C_proseg.csv")
cmA.to_csv(cmA_path, index=False)
cmB.to_csv(cmB_path, index=False)
cmC.to_csv(cmC_path, index=False)
print("Saved:", cmA_path)
print("Saved:", cmB_path)
print("Saved:", cmC_path)

# -------------------------
# 6) Fair comparison using a pooled threshold (computed once across A+B+C)
# -------------------------
pooled = pd.concat(
    [cmA.get("mean_vsi", pd.Series(dtype=float)),
     cmB.get("mean_vsi", pd.Series(dtype=float)),
     cmC.get("mean_vsi", pd.Series(dtype=float))],
    ignore_index=True
)

thr = float(pooled.quantile(POOLED_BAD_QUANTILE)) if len(pooled) else np.nan

summary = pd.DataFrame([
    summarize(cmA, "A_model", thr),
    summarize(cmB, "B_baysor", thr),
    summarize(cmC, "C_proseg", thr),
])

summary_path = os.path.join(OUT_DIR, "segmentation_comparison_summary.csv")
summary.to_csv(summary_path, index=False)

print("\n=== Comparison summary (higher VSI is better, lower low_integrity_frac is better) ===")
print(summary)
print("\nSaved:", summary_path)

























#!/usr/bin/env python3
from __future__ import annotations

import os
import argparse
import numpy as np
import pandas as pd
import ovrlpy

# -------------------------
# CONFIG (UPDATE THESE PATHS IF YOU WANT DEFAULTS)
# -------------------------
RAW_TX_PATH = "../downstream_task1/datasets/HumanLiverCancerPatient1_detected_transcripts.csv"
OUT_DIR = "../downstream_task1/EVALUATION"
os.makedirs(OUT_DIR, exist_ok=True)

# Optional fallback if --segmentations is not passed
DEFAULT_SEGMENTATIONS = {
    "A_model": "",
    "B_baysor": "",
    "C_proseg": "",
}

# -------------------------
# ovrlpy params
# -------------------------
GRIDSIZE = 1
MIN_TRANSCRIPTS_PSEUDOCELLS = 20
KDE_BW = 2.5
N_PCA = 30
N_WORKERS = 8

# optional: filter out very low signal AFTER sampling (set to None to disable)
MIN_SIGNAL = None  # e.g. 0.10 or None

# comparison settings
POOLED_BAD_QUANTILE = 0.15    # "worst 15%" cutoff computed on pooled methods
MIN_TX_FOR_FAIR = 50          # for "large cell" subset comparisons

# Keying tolerance: use rounding to join transcripts between RAW and ASSIGNMENTS
KEY_DECIMALS = 3


# -------------------------
# Helper utilities
# -------------------------
def _col_as_series(df: pd.DataFrame, name: str) -> pd.Series:
    """Return df[name] as a Series even if name is duplicated (then take the first)."""
    obj = df[name]
    if isinstance(obj, pd.DataFrame):
        return obj.iloc[:, 0]
    return obj


def make_tx_key(df: pd.DataFrame, *, x="x", y="y", z="z", gene="gene", decimals=3) -> pd.Series:
    xr = pd.to_numeric(_col_as_series(df, x), errors="coerce").round(decimals).astype("float64")
    yr = pd.to_numeric(_col_as_series(df, y), errors="coerce").round(decimals).astype("float64")
    zr = pd.to_numeric(_col_as_series(df, z), errors="coerce").round(decimals).astype("float64")
    g = _col_as_series(df, gene).astype(str)

    fx = xr.map(lambda v: f"{v:.{decimals}f}")
    fy = yr.map(lambda v: f"{v:.{decimals}f}")
    fz = zr.map(lambda v: f"{v:.{decimals}f}")

    return g.str.cat(fx, sep="|").str.cat(fy, sep="|").str.cat(fz, sep="|")


def load_raw_transcripts(raw_path: str) -> pd.DataFrame:
    tx = pd.read_csv(raw_path, low_memory=False)

    if "global_x" in tx.columns:
        tx["x"] = _col_as_series(tx, "global_x")
    elif "x" not in tx.columns:
        raise ValueError("RAW transcripts missing x/global_x")

    if "global_y" in tx.columns:
        tx["y"] = _col_as_series(tx, "global_y")
    elif "y" not in tx.columns:
        raise ValueError("RAW transcripts missing y/global_y")

    if "global_z" in tx.columns:
        tx["z"] = _col_as_series(tx, "global_z")
    elif "z" not in tx.columns:
        raise ValueError("RAW transcripts missing z/global_z")

    if "gene" not in tx.columns:
        raise ValueError(f"RAW transcripts missing 'gene'. Columns={list(tx.columns)}")

    tx["x"] = pd.to_numeric(_col_as_series(tx, "x"), errors="raise").astype("float32")
    tx["y"] = pd.to_numeric(_col_as_series(tx, "y"), errors="raise").astype("float32")
    tx["z"] = pd.to_numeric(_col_as_series(tx, "z"), errors="raise").astype("float32")
    tx["gene"] = _col_as_series(tx, "gene").astype(str)

    tx["tx_key"] = make_tx_key(tx, decimals=KEY_DECIMALS)
    return tx


def load_global_assignments(parquet_path: str, *, cell_col="global_cell_id") -> pd.DataFrame:
    """
    Loads transcript assignments produced by tile pipelines:
    expected columns include x,y,z,gene and global_cell_id.
    """
    cols_needed = ["x", "y", "z", "gene", cell_col]
    df = pd.read_parquet(parquet_path)

    miss = set(cols_needed) - set(df.columns)
    if miss:
        raise ValueError(f"{parquet_path} missing columns {miss}. Columns={list(df.columns)}")

    df = df[cols_needed].copy()
    df["x"] = pd.to_numeric(df["x"], errors="coerce").astype("float32")
    df["y"] = pd.to_numeric(df["y"], errors="coerce").astype("float32")
    df["z"] = pd.to_numeric(df["z"], errors="coerce").astype("float32")
    df["gene"] = df["gene"].astype(str)

    df[cell_col] = pd.to_numeric(df[cell_col], errors="coerce").astype("Int64")
    df = df.dropna(subset=[cell_col]).copy()
    df[cell_col] = df[cell_col].astype(np.int64)

    df = df[df[cell_col] > 0].copy()
    df["tx_key"] = make_tx_key(df, decimals=KEY_DECIMALS)

    return df[["tx_key", cell_col]]


def per_cell_metrics(
    tx_base: pd.DataFrame,
    assign: pd.DataFrame,
    name: str,
    *,
    key_col="tx_key",
    cell_col="global_cell_id",
) -> pd.DataFrame:
    """
    tx_base: must contain [tx_key, gene, vsi, signal]
    assign : must contain [tx_key, global_cell_id]
    """
    merged = tx_base.merge(assign, on=key_col, how="inner")

    if len(merged) == 0:
        return pd.DataFrame(
            columns=[cell_col, "mean_vsi", "median_vsi", "mean_signal", "n_transcripts", "n_genes", "segmentation"]
        )

    cm = (
        merged.groupby(cell_col, as_index=False)
        .agg(
            mean_vsi=("vsi", "mean"),
            median_vsi=("vsi", "median"),
            mean_signal=("signal", "mean"),
            n_transcripts=("gene", "size"),
            n_genes=("gene", "nunique"),
        )
    )
    cm["segmentation"] = name
    return cm


def summarize(cm: pd.DataFrame, name: str, thr: float) -> dict:
    cm = cm.copy()
    if len(cm) == 0 or not np.isfinite(thr):
        return {
            "segmentation": name,
            "n_cells": int(len(cm)),
            f"pooled_thr(q={POOLED_BAD_QUANTILE:.2f})": float(thr) if np.isfinite(thr) else np.nan,
            "low_integrity_frac": np.nan,
            "median_mean_vsi": np.nan,
            "tx_weighted_mean_vsi": np.nan,
            f"median_mean_vsi_nTx>={MIN_TX_FOR_FAIR}": np.nan,
            f"n_cells_nTx>={MIN_TX_FOR_FAIR}": 0,
        }

    cm["low_integrity"] = cm["mean_vsi"] < thr
    tx_weighted = (cm["mean_vsi"] * cm["n_transcripts"]).sum() / max(cm["n_transcripts"].sum(), 1)
    big = cm[cm["n_transcripts"] >= MIN_TX_FOR_FAIR]

    return {
        "segmentation": name,
        "n_cells": int(len(cm)),
        f"pooled_thr(q={POOLED_BAD_QUANTILE:.2f})": float(thr),
        "low_integrity_frac": float(cm["low_integrity"].mean()),
        "median_mean_vsi": float(cm["mean_vsi"].median()),
        "tx_weighted_mean_vsi": float(tx_weighted),
        f"median_mean_vsi_nTx>={MIN_TX_FOR_FAIR}": float(big["mean_vsi"].median()) if len(big) else np.nan,
        f"n_cells_nTx>={MIN_TX_FOR_FAIR}": int(len(big)),
    }


def join_rate(tx_base: pd.DataFrame, assign: pd.DataFrame, label: str) -> float:
    n_tx = len(tx_base)
    n_hit = int(tx_base["tx_key"].isin(assign["tx_key"]).sum())
    pct = 100.0 * n_hit / max(n_tx, 1)
    print(f"[JOIN] {label}: matched {n_hit}/{n_tx} transcripts ({pct:.2f}%)")
    return pct


def parse_segmentations(segmentations_args: list[str] | None) -> dict[str, str]:
    """
    Parse items like:
      A_model=/path/to/a.parquet
      B_baysor=/path/to/b.parquet
    """
    if not segmentations_args:
        return DEFAULT_SEGMENTATIONS.copy()

    segmentations = {}
    for item in segmentations_args:
        if "=" not in item:
            raise ValueError(
                f"Invalid segmentation entry: '{item}'. Expected format name=path"
            )
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()

        if not name:
            raise ValueError(f"Empty segmentation name in entry: '{item}'")
        if not path:
            raise ValueError(f"Empty segmentation path in entry: '{item}'")

        segmentations[name] = path

    return segmentations


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate any number of segmentation assignment files on a shared ovrlpy VSI map."
    )
    parser.add_argument(
        "--raw-tx-path",
        default=RAW_TX_PATH,
        help="Path to raw transcripts CSV",
    )
    parser.add_argument(
        "--out-dir",
        default=OUT_DIR,
        help="Output directory",
    )
    parser.add_argument(
        "--segmentations",
        nargs="+",
        default=None,
        help="List of segmentation inputs as name=path",
    )
    args = parser.parse_args()

    raw_tx_path = args.raw_tx_path
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    segmentations = parse_segmentations(args.segmentations)
    if len(segmentations) == 0:
        raise ValueError("No segmentations provided.")

    print("==== SEGMENTATIONS ====")
    for name, path in segmentations.items():
        print(f"{name}: {path}")

    # -------------------------
    # 1) Load MASTER transcripts and build tx_key
    # -------------------------
    tx0 = load_raw_transcripts(raw_tx_path)

    # ovrlpy needs (gene,x,y,z)
    tx_for_ovrlp = tx0[["gene", "x", "y", "z"]].copy()

    # -------------------------
    # 2) Run ovrlpy ONCE on master transcripts (segmentation-free)
    # -------------------------
    dataset = ovrlpy.Ovrlp(
        tx_for_ovrlp,
        KDE_bandwidth=KDE_BW,
        n_components=N_PCA,
        n_workers=N_WORKERS,
    )

    dataset.analyse(gridsize=GRIDSIZE, min_transcripts=MIN_TRANSCRIPTS_PSEUDOCELLS, fit_umap=False)

    integrity = dataset.integrity_map
    signal = dataset.signal_map
    x0_origin, y0_origin = dataset.origin
    gs = dataset.gridsize

    print("VSI map shape:", integrity.shape, "origin:", (x0_origin, y0_origin), "gridsize:", gs)

    # -------------------------
    # 3) Sample VSI + signal PER TRANSCRIPT from master transcripts (once)
    # -------------------------
    x = tx0["x"].to_numpy()
    y = tx0["y"].to_numpy()

    col = np.floor((x - x0_origin) / gs).astype(int)
    row = np.floor((y - y0_origin) / gs).astype(int)

    h, w = integrity.shape
    in_bounds = (row >= 0) & (row < h) & (col >= 0) & (col < w)

    tx_base = tx0.loc[in_bounds, ["tx_key", "gene"]].copy()
    tx_base["vsi"] = integrity[row[in_bounds], col[in_bounds]]
    tx_base["signal"] = signal[row[in_bounds], col[in_bounds]]

    if MIN_SIGNAL is not None:
        tx_base = tx_base.loc[tx_base["signal"] >= float(MIN_SIGNAL)].copy()

    master_with_vsi_path = os.path.join(out_dir, "transcripts_master_with_vsi.parquet")
    tx_base.to_parquet(master_with_vsi_path, index=False)
    print("Saved:", master_with_vsi_path)

    # -------------------------
    # 4) Load segmentation assignments dynamically
    # -------------------------
    assignments = {}
    for name, path in segmentations.items():
        assignments[name] = load_global_assignments(path, cell_col="global_cell_id")

    # Report join coverage
    join_rows = []
    for name, assign in assignments.items():
        jr = join_rate(tx_base, assign, name)
        join_rows.append({"segmentation": name, "join_rate_pct": jr})

    join_report = pd.DataFrame(join_rows)
    join_report_path = os.path.join(out_dir, "join_rates.csv")
    join_report.to_csv(join_report_path, index=False)
    print("Saved:", join_report_path)

    # -------------------------
    # 5) Compute per-cell metrics for all methods on SAME VSI map
    # -------------------------
    cell_metrics = {}
    for name, assign in assignments.items():
        cm = per_cell_metrics(tx_base, assign, name, key_col="tx_key", cell_col="global_cell_id")
        cell_metrics[name] = cm

        cm_path = os.path.join(out_dir, f"cell_metrics_{name}.csv")
        cm.to_csv(cm_path, index=False)
        print("Saved:", cm_path)

    # -------------------------
    # 6) Fair comparison using a pooled threshold across all methods
    # -------------------------
    pooled = pd.concat(
        [cm.get("mean_vsi", pd.Series(dtype=float)) for cm in cell_metrics.values()],
        ignore_index=True
    )

    thr = float(pooled.quantile(POOLED_BAD_QUANTILE)) if len(pooled) else np.nan

    summary = pd.DataFrame([
        summarize(cm, name, thr)
        for name, cm in cell_metrics.items()
    ])

    summary_path = os.path.join(out_dir, "segmentation_comparison_summary.csv")
    summary.to_csv(summary_path, index=False)

    print("\n=== Comparison summary (higher VSI is better, lower low_integrity_frac is better) ===")
    print(summary)
    print("\nSaved:", summary_path)


if __name__ == "__main__":
    main()