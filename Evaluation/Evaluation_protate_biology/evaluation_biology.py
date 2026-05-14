#!/usr/bin/env python3
"""
BIOLOGICAL_DOWNSTREAM_EVALUATION_PROSTATE.py

Biology-driven downstream evaluation for Vizgen/VZ FFPE prostate cancer spatial
transcriptomics data, comparing transcript-to-cell assignment outputs from:
  - our_model
  - baysor
  - proseg

This script is prostate-cancer specific and focuses on downstream biological
interpretability after segmentation.

Major analyses
--------------
1) AUCell/rank-based marker signature scoring
   - more robust than mean/z-score for sparse spatial transcriptomics
   - assigns prostate/TME cell states from marker signatures

2) Automatic marker discovery from each tool
   - finds high-AUROC marker genes for inferred cell states
   - compares whether tools recover coherent biology

3) Tumor-vs-normal region detection
   - tumor-like epithelial score
   - normal/luminal epithelial score
   - tumor region label per cell
   - tumor-region neighborhood structure

4) Spatial niche analysis
   - CAF-tumor proximity
   - immune exclusion / immune infiltration around tumor cells
   - tumor-immune and tumor-CAF neighborhood enrichment

5) Contamination analysis
   - epithelial markers inside stromal/immune compartments
   - immune/stromal markers inside epithelial compartments

6) Ligand-receptor proximity analysis
   - prostate/TME relevant ligand-receptor pairs
   - neighbor-based LR enrichment

Input
-----
Each tool should be passed as:
  --tool name=/path/to/transcript_assignments.parquet

The input table should contain columns that can be normalized to:
  x, y, z, gene, cell_id

Optional:
  count

Recommended use
---------------
Apply the same minimum transcript-per-cell filter to all tools:
  --min_tx_cell 35

Outputs
-------
Inside --out_dir:
  biological_downstream_summary.csv
  per_tool_celltype_assignments.csv
  per_tool_marker_auroc.csv
  per_tool_auto_markers.csv
  per_tool_marker_dotplot.csv
  per_tool_celltype_composition.csv
  per_tool_negative_marker_contamination.csv
  per_tool_neighborhood_enrichment.csv
  per_tool_ligand_receptor.csv
  per_tool_spatial_entropy.csv
  per_tool_tumor_regions.csv
  per_tool_spatial_niches.csv
  biological_downstream_report.pdf
  biological_downstream_run_info.json
"""

from __future__ import annotations

import os
import json
import time
import argparse
from contextlib import contextmanager

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

def log(msg: str):
    print(msg, flush=True)


@contextmanager
def timed(msg: str):
    t0 = time.time()
    log(f"[START] {msg}")
    try:
        yield
    finally:
        log(f"[DONE ] {msg} | {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------
# Prostate cancer / TME biology
# ---------------------------------------------------------------------

# Broad prostate cancer and tumor-microenvironment signatures.
# Genes absent from the assay panel are ignored automatically.
MARKER_SETS = {
    "Luminal_Epithelial": [
        "KRT8", "KRT18", "KRT19", "EPCAM", "KLK3", "ACPP", "NKX3-1", "AR"
    ],
    "Basal_Epithelial": [
        "KRT5", "KRT14", "TP63", "KRT15", "DST"
    ],
    "Tumor_Proliferative": [
        "MKI67", "TOP2A", "UBE2C", "CENPF", "PCNA", "BIRC5", "CDK1"
    ],
    "Tumor_EMT_Stress": [
        "VIM", "ZEB1", "ZEB2", "SNAI2", "FN1", "ITGA5", "MMP2", "MMP9"
    ],
    "Fibroblast_CAF": [
        "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2", "FAP", "PDGFRA", "PDGFRB"
    ],
    "Endothelial": [
        "PECAM1", "VWF", "KDR", "FLT1", "CLDN5", "ENG", "ESAM"
    ],
    "T_cell": [
        "CD3D", "CD3E", "CD2", "TRAC", "IL7R", "CD4", "CD8A", "CD8B"
    ],
    "B_cell": [
        "MS4A1", "CD79A", "CD79B", "BANK1", "MZB1"
    ],
    "Myeloid_Macrophage": [
        "LYZ", "CD68", "CSF1R", "LST1", "TYROBP", "FCGR3A", "C1QA", "C1QB"
    ],
    "Plasma": [
        "MZB1", "JCHAIN", "IGHG1", "IGHG3", "IGKC", "XBP1"
    ],
    "Smooth_Muscle_Pericyte": [
        "ACTA2", "TAGLN", "MYH11", "RGS5", "MCAM", "CSPG4"
    ],
}

# Marker groups for targeted biology beyond cell type assignment.
TUMOR_SIGNATURE = [
    "EPCAM", "KRT8", "KRT18", "KRT19", "MKI67", "TOP2A", "UBE2C", "CENPF", "VIM", "FN1", "MMP2"
]
NORMAL_LUMINAL_SIGNATURE = [
    "KLK3", "ACPP", "NKX3-1", "AR", "KRT8", "KRT18"
]
CAF_SIGNATURE = [
    "COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2", "FAP", "PDGFRA", "PDGFRB"
]
IMMUNE_SIGNATURE = [
    "PTPRC", "CD3D", "CD3E", "CD2", "TRAC", "LYZ", "CD68", "CSF1R", "MS4A1", "CD79A"
]
EPITHELIAL_SIGNATURE = [
    "EPCAM", "KRT8", "KRT18", "KRT19", "KRT5", "KRT14", "TP63"
]

# Negative-marker contamination rules.
NEGATIVE_MARKER_SETS = {
    "Luminal_Epithelial": ["PTPRC", "CD3D", "CD68", "COL1A1", "COL1A2", "PECAM1"],
    "Basal_Epithelial": ["PTPRC", "CD3D", "CD68", "COL1A1", "COL1A2", "PECAM1"],
    "Tumor_Proliferative": ["PTPRC", "CD3D", "CD68", "COL1A1", "COL1A2", "PECAM1"],
    "Tumor_EMT_Stress": ["PTPRC", "CD3D", "CD68", "PECAM1"],
    "Fibroblast_CAF": ["EPCAM", "KRT8", "KRT18", "KRT19", "PTPRC", "CD3D"],
    "Endothelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CD3D", "CD68"],
    "T_cell": ["EPCAM", "KRT8", "KRT18", "KRT19", "COL1A1", "PECAM1"],
    "B_cell": ["EPCAM", "KRT8", "KRT18", "KRT19", "COL1A1", "PECAM1"],
    "Myeloid_Macrophage": ["EPCAM", "KRT8", "KRT18", "KRT19", "COL1A1", "PECAM1"],
    "Plasma": ["EPCAM", "KRT8", "KRT18", "KRT19", "COL1A1", "PECAM1"],
    "Smooth_Muscle_Pericyte": ["EPCAM", "KRT8", "KRT18", "KRT19", "PTPRC", "CD3D"],
}

# Prostate cancer / TME ligand-receptor pairs.
LR_PAIRS = [
    ("TGFB1", "TGFBR1"),
    ("TGFB1", "TGFBR2"),
    ("CXCL12", "CXCR4"),
    ("CXCL12", "ACKR3"),
    ("VEGFA", "KDR"),
    ("VEGFA", "FLT1"),
    ("PDGFB", "PDGFRB"),
    ("PDGFA", "PDGFRA"),
    ("FGF2", "FGFR1"),
    ("EGF", "EGFR"),
    ("HGF", "MET"),
    ("MIF", "CD74"),
    ("MIF", "CXCR4"),
    ("CCL2", "CCR2"),
    ("CCL5", "CCR5"),
    ("CXCL9", "CXCR3"),
    ("CXCL10", "CXCR3"),
    ("IL6", "IL6R"),
    ("JAG1", "NOTCH1"),
    ("DLL4", "NOTCH1"),
    ("SEMA3A", "NRP1"),
    ("SEMA3F", "NRP2"),
    ("ITGB1", "VCAM1"),
    ("CD274", "PDCD1"),
]


CELL_ID_CANDIDATES = [
    "cell_id", "global_cell_id", "cell", "cellID", "segmentation", "assignment",
    "instance_id", "object_id", "cell_index", "label"
]
GENE_CANDIDATES = ["gene", "feature_name", "gene_name", "target"]
X_CANDIDATES = ["x", "global_x", "x_location", "xcoord", "X"]
Y_CANDIDATES = ["y", "global_y", "y_location", "ycoord", "Y"]
Z_CANDIDATES = ["z", "global_z", "z_global", "z_location", "zcoord", "Z"]


TOOL_ORDER = ["our_model", "baysor", "proseg"]


def preferred_tool_sort_key(name: str):
    order = {tool: i for i, tool in enumerate(TOOL_ORDER)}
    return (order.get(name, 999), name)


def ordered_tools_present(values):
    vals = [str(v) for v in values]
    return [t for t in TOOL_ORDER if t in vals] + sorted([t for t in set(vals) if t not in TOOL_ORDER])


# ---------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------

def first_present(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


def load_table(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def normalize_assignment_schema(df: pd.DataFrame, tool_name: str) -> pd.DataFrame:
    df = df.copy()
    cols = set(df.columns)

    xcol = first_present(cols, X_CANDIDATES)
    ycol = first_present(cols, Y_CANDIDATES)
    zcol = first_present(cols, Z_CANDIDATES)
    gcol = first_present(cols, GENE_CANDIDATES)
    ccol = first_present(cols, CELL_ID_CANDIDATES)

    rename = {}
    if xcol and xcol != "x":
        rename[xcol] = "x"
    if ycol and ycol != "y":
        rename[ycol] = "y"
    if zcol and zcol != "z":
        rename[zcol] = "z"
    if gcol and gcol != "gene":
        rename[gcol] = "gene"
    if ccol and ccol != "cell_id":
        rename[ccol] = "cell_id"
    if rename:
        df = df.rename(columns=rename)

    required = {"x", "y", "z", "gene"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"[{tool_name}] Missing required columns {sorted(missing)}. Found columns: {list(df.columns)}")
    if "cell_id" not in df.columns:
        raise ValueError(f"[{tool_name}] No cell_id-like column found. Tried: {CELL_ID_CANDIDATES}")
    if "count" not in df.columns:
        df["count"] = 1.0

    df["x"] = pd.to_numeric(df["x"], errors="coerce").astype(np.float32)
    df["y"] = pd.to_numeric(df["y"], errors="coerce").astype(np.float32)
    df["z"] = pd.to_numeric(df["z"], errors="coerce").astype(np.float32)
    df["gene"] = df["gene"].astype(str)
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(1.0).astype(np.float32)
    df["cell_id"] = pd.to_numeric(df["cell_id"], errors="coerce").fillna(0).astype(np.int64)

    df = df[np.isfinite(df["x"]) & np.isfinite(df["y"]) & np.isfinite(df["z"])].copy()
    df = df[df["cell_id"] > 0].copy()
    df["tool"] = tool_name
    return df


def filter_cells_by_min_tx(df: pd.DataFrame, min_tx_cell: int) -> pd.DataFrame:
    if min_tx_cell <= 0 or df.empty:
        return df
    counts = df.groupby("cell_id")["count"].sum()
    keep = counts[counts >= int(min_tx_cell)].index
    return df[df["cell_id"].isin(keep)].copy()


def build_cell_gene_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    M = (
        df.groupby(["cell_id", "gene"], as_index=False)["count"]
        .sum()
        .pivot(index="cell_id", columns="gene", values="count")
        .fillna(0.0)
        .astype(np.float32)
    )
    M.index = M.index.astype(np.int64)
    return M.sort_index(axis=0).sort_index(axis=1)


def compute_centroids_and_qc(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["cell_id", "cx", "cy", "cz", "n_transcripts", "n_genes"])
    return df.groupby("cell_id", as_index=False).agg(
        cx=("x", "mean"),
        cy=("y", "mean"),
        cz=("z", "mean"),
        n_transcripts=("count", "sum"),
        n_genes=("gene", "nunique"),
    )


def log_normalize_cpm(M: pd.DataFrame) -> pd.DataFrame:
    if M.empty:
        return M.copy()
    X = M.to_numpy(np.float32)
    X = normalize(X, norm="l1", axis=1)
    X = np.log1p(1e4 * X)
    return pd.DataFrame(X, index=M.index, columns=M.columns)


# ---------------------------------------------------------------------
# AUCell / rank-based scoring
# ---------------------------------------------------------------------

def aucell_score_table(M_counts: pd.DataFrame, marker_sets: dict[str, list[str]], auc_top_frac: float = 0.15) -> pd.DataFrame:
    """
    AUCell-like rank-based scoring.

    For each cell:
      1. Rank genes by expression descending.
      2. Take the top auc_top_frac genes.
      3. Score each signature by enrichment of its marker genes in this top-ranked set.

    Score is normalized by the number of marker genes present.
    This is more robust than mean expression when data are sparse or zero-inflated.
    """
    if M_counts.empty:
        return pd.DataFrame()

    genes = np.asarray(M_counts.columns.astype(str))
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    X = M_counts.to_numpy(np.float32)
    n_cells, n_genes = X.shape
    top_n = max(10, int(np.ceil(float(auc_top_frac) * n_genes)))
    top_n = min(top_n, n_genes)

    marker_indices = {}
    for ct, markers in marker_sets.items():
        idx = [gene_to_idx[g] for g in markers if g in gene_to_idx]
        marker_indices[ct] = np.asarray(idx, dtype=np.int64)

    out = np.zeros((n_cells, len(marker_sets)), dtype=np.float32)
    ct_names = list(marker_sets.keys())

    for i in range(n_cells):
        row = X[i]
        # Descending expression. Stable enough for sparse data.
        top_idx = np.argpartition(-row, kth=top_n - 1)[:top_n]
        top_set = set(top_idx.tolist())
        for j, ct in enumerate(ct_names):
            idx = marker_indices[ct]
            if idx.size == 0:
                out[i, j] = 0.0
                continue
            hits = sum((g in top_set) for g in idx)
            expected = top_n / max(1, n_genes)
            raw = hits / idx.size
            # enrichment over random expectation, clipped to avoid excessive values
            out[i, j] = float(raw / (expected + 1e-6))

    # per-cell normalize scores to make margins comparable
    out = out / (out.max(axis=1, keepdims=True) + 1e-6)
    return pd.DataFrame(out, index=M_counts.index, columns=ct_names)


def marker_score_table_zscore(Xlog: pd.DataFrame, marker_sets: dict[str, list[str]]) -> pd.DataFrame:
    if Xlog.empty:
        return pd.DataFrame()
    Xz = (Xlog - Xlog.mean(axis=0)) / (Xlog.std(axis=0) + 1e-6)
    rows = {}
    genes = set(Xz.columns)
    for ct, markers in marker_sets.items():
        present = [g for g in markers if g in genes]
        if present:
            rows[ct] = Xz[present].mean(axis=1).to_numpy(np.float32)
        else:
            rows[ct] = np.zeros(Xz.shape[0], dtype=np.float32)
    return pd.DataFrame(rows, index=Xz.index)


def assign_celltypes(score_df: pd.DataFrame, min_margin: float = 0.05, min_score: float = 0.05) -> pd.DataFrame:
    if score_df.empty:
        return pd.DataFrame(columns=["cell_id", "celltype", "best_score", "second_score", "score_margin"])

    vals = score_df.to_numpy(np.float32)
    order = np.argsort(vals, axis=1)
    best_idx = order[:, -1]
    second_idx = order[:, -2] if vals.shape[1] > 1 else order[:, -1]

    best_score = vals[np.arange(vals.shape[0]), best_idx]
    second_score = vals[np.arange(vals.shape[0]), second_idx]
    margin = best_score - second_score

    cts = np.asarray(score_df.columns)
    labels = cts[best_idx].astype(object)
    labels[(margin < float(min_margin)) | (best_score < float(min_score))] = "Unknown"

    return pd.DataFrame({
        "cell_id": score_df.index.astype(np.int64),
        "celltype": labels,
        "best_score": best_score,
        "second_score": second_score,
        "score_margin": margin,
    })


def signature_auroc_metrics(score_df: pd.DataFrame, assignments: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if score_df.empty or assignments.empty:
        return pd.DataFrame(), {"mean_marker_signature_AUROC": np.nan}

    ann = assignments.set_index("cell_id").loc[score_df.index]
    rows = []
    for ct in score_df.columns:
        y = (ann["celltype"].to_numpy() == ct).astype(int)
        if y.sum() < 3 or y.sum() == len(y):
            continue
        try:
            auc = roc_auc_score(y, score_df[ct].to_numpy())
        except Exception:
            auc = np.nan
        rows.append({"celltype": ct, "marker_signature_AUROC": float(auc), "n_cells_type": int(y.sum())})
    df = pd.DataFrame(rows)
    return df, {"mean_marker_signature_AUROC": float(np.nanmean(df["marker_signature_AUROC"])) if not df.empty else np.nan}


def marker_dotplot(Xlog: pd.DataFrame, assignments: pd.DataFrame, marker_sets: dict[str, list[str]], tool_name: str) -> pd.DataFrame:
    if Xlog.empty or assignments.empty:
        return pd.DataFrame()
    meta = assignments.set_index("cell_id").loc[Xlog.index]
    all_markers = sorted(set(sum(marker_sets.values(), [])))
    all_markers = [g for g in all_markers if g in Xlog.columns]
    rows = []
    for ct in sorted(meta["celltype"].unique()):
        if ct == "Unknown":
            continue
        idx = meta["celltype"] == ct
        if idx.sum() == 0:
            continue
        sub = Xlog.loc[idx.to_numpy(), all_markers]
        for g in all_markers:
            expr = sub[g].to_numpy()
            rows.append({
                "tool": tool_name,
                "celltype": ct,
                "gene": g,
                "avg_expr": float(np.mean(expr)),
                "pct_expr": float(np.mean(expr > 0) * 100.0),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Automatic marker discovery
# ---------------------------------------------------------------------

def discover_markers_auc(Xlog: pd.DataFrame, assignments: pd.DataFrame, tool_name: str, top_n: int = 10, min_cells: int = 10) -> tuple[pd.DataFrame, dict]:
    """
    Data-driven marker discovery:
    for each inferred cell state, compute gene AUROC one-vs-rest and keep top genes.
    """
    if Xlog.empty or assignments.empty:
        return pd.DataFrame(), {"mean_auto_marker_AUROC": np.nan}

    meta = assignments.set_index("cell_id").loc[Xlog.index]
    genes = Xlog.columns.to_numpy()
    X = Xlog.to_numpy(np.float32)
    rows = []
    cluster_best_aucs = []

    for ct in sorted(set(meta["celltype"]) - {"Unknown"}):
        y = (meta["celltype"].to_numpy() == ct).astype(int)
        if y.sum() < min_cells or y.sum() == len(y):
            continue
        aucs = []
        mean_in = X[y == 1].mean(axis=0)
        mean_out = X[y == 0].mean(axis=0)
        logfc = np.log2((mean_in + 1e-3) / (mean_out + 1e-3))
        for j, g in enumerate(genes):
            try:
                auc = roc_auc_score(y, X[:, j])
            except Exception:
                auc = np.nan
            aucs.append(auc)
        aucs = np.asarray(aucs, dtype=np.float32)
        order = np.lexsort((-logfc, -aucs))
        top = order[:top_n]
        cluster_best_aucs.append(float(np.nanmean(aucs[top])))
        for rank, j in enumerate(top, start=1):
            rows.append({
                "tool": tool_name,
                "celltype": ct,
                "rank": rank,
                "gene": str(genes[j]),
                "auroc": float(aucs[j]),
                "logFC": float(logfc[j]),
                "mean_in": float(mean_in[j]),
                "mean_out": float(mean_out[j]),
            })

    out = pd.DataFrame(rows)
    return out, {"mean_auto_marker_AUROC": float(np.nanmean(cluster_best_aucs)) if cluster_best_aucs else np.nan}


# ---------------------------------------------------------------------
# Contamination
# ---------------------------------------------------------------------

def contamination_metrics(Xlog: pd.DataFrame, assignments: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if Xlog.empty or assignments.empty:
        return pd.DataFrame(), {"mean_negative_marker_contamination": np.nan}

    meta = assignments.set_index("cell_id").loc[Xlog.index]
    rows = []

    for ct in sorted(set(meta["celltype"]) - {"Unknown"}):
        cells = meta["celltype"] == ct
        if cells.sum() < 3:
            continue

        own = [g for g in MARKER_SETS.get(ct, []) if g in Xlog.columns]
        neg = [g for g in NEGATIVE_MARKER_SETS.get(ct, []) if g in Xlog.columns]

        own_expr = float(Xlog.loc[cells.to_numpy(), own].mean().mean()) if own else np.nan
        neg_expr = float(Xlog.loc[cells.to_numpy(), neg].mean().mean()) if neg else np.nan
        ratio = float(neg_expr / (own_expr + 1e-6)) if np.isfinite(own_expr) and np.isfinite(neg_expr) else np.nan

        rows.append({
            "celltype": ct,
            "n_cells": int(cells.sum()),
            "own_marker_expr": own_expr,
            "negative_marker_expr": neg_expr,
            "negative_to_own_marker_ratio": ratio,
        })

    df = pd.DataFrame(rows)
    return df, {"mean_negative_marker_contamination": float(np.nanmean(df["negative_to_own_marker_ratio"])) if not df.empty else np.nan}


# ---------------------------------------------------------------------
# Spatial helpers
# ---------------------------------------------------------------------

def build_spatial_knn(coords, k=10, algorithm="kd_tree"):
    # Clean + safe numpy conversion
    coords = np.asarray(coords, dtype=np.float32)

    # Remove NaNs if any
    if np.isnan(coords).any():
        coords = coords[~np.isnan(coords).any(axis=1)]

    n, d = coords.shape
    if n < 3:
        return np.empty((0, 0), dtype=np.int64)

    kk = min(int(k) + 1, n)

    # ✅ Use sklearn ONLY (fast and stable)
    nn = NearestNeighbors(n_neighbors=kk, algorithm=algorithm, n_jobs=-1)
    nn.fit(coords)

    indices = nn.kneighbors(coords, return_distance=False)

    # Remove self-neighbor
    if indices.shape[1] > 1:
        return indices[:, 1:].astype(np.int64)

    return np.empty((n, 0), dtype=np.int64)


def neighborhood_enrichment(assignments, centroids, k, seed, algorithm="kd_tree"):
    ann = assignments.copy()
    ann = ann[ann["celltype"] != "Unknown"].copy()

    if ann.shape[0] < 10:
        return pd.DataFrame(), {
            "mean_abs_neighborhood_log2_enrichment": np.nan,
            "same_type_neighbor_fraction": np.nan,
        }

    coords = ann[["cx", "cy", "cz"]].to_numpy(np.float32)
    labels_str = ann["celltype"].astype(str).to_numpy()

    idx = build_spatial_knn(coords, k=k, algorithm=algorithm)
    if idx.size == 0:
        return pd.DataFrame(), {
            "mean_abs_neighborhood_log2_enrichment": np.nan,
            "same_type_neighbor_fraction": np.nan,
        }

    celltypes, labels = np.unique(labels_str, return_inverse=True)
    n_types = len(celltypes)

    src = np.repeat(labels, idx.shape[1])
    dst = labels[idx.reshape(-1)]

    obs_counts = np.zeros((n_types, n_types), dtype=np.float64)
    np.add.at(obs_counts, (src, dst), 1)

    row_sums = obs_counts.sum(axis=1, keepdims=True)
    obs_prop = obs_counts / np.maximum(row_sums, 1)

    # Fast expected value from global cell-type frequency
    freq = np.bincount(labels, minlength=n_types).astype(np.float64)
    freq = freq / freq.sum()
    exp_prop = np.tile(freq[None, :], (n_types, 1))

    log2_enrich = np.log2((obs_prop + 1e-6) / (exp_prop + 1e-6))

    rows = []
    for i, src_ct in enumerate(celltypes):
        for j, dst_ct in enumerate(celltypes):
            rows.append({
                "source_celltype": src_ct,
                "neighbor_celltype": dst_ct,
                "observed_fraction": float(obs_prop[i, j]),
                "expected_fraction": float(exp_prop[i, j]),
                "log2_enrichment": float(log2_enrich[i, j]),
            })

    out = pd.DataFrame(rows)

    same_type_neighbor_fraction = float(np.mean(labels[idx] == labels[:, None]))

    return out, {
        "mean_abs_neighborhood_log2_enrichment": float(np.nanmean(np.abs(out["log2_enrichment"]))),
        "same_type_neighbor_fraction": same_type_neighbor_fraction,
    }


def spatial_entropy(assignments: pd.DataFrame, centroids: pd.DataFrame, bin_xy: float) -> tuple[pd.DataFrame, dict]:
    ann = assignments.copy()
    ann = ann[ann["celltype"] != "Unknown"].copy()
    if ann.empty:
        return pd.DataFrame(), {"mean_spatial_celltype_entropy": np.nan, "mean_dominant_celltype_fraction": np.nan}

    ann["bin_x"] = np.floor(ann["cx"] / float(bin_xy)).astype(int)
    ann["bin_y"] = np.floor(ann["cy"] / float(bin_xy)).astype(int)
    ann["bin"] = ann["bin_x"].astype(str) + "_" + ann["bin_y"].astype(str)

    rows = []
    for b, sub in ann.groupby("bin"):
        counts = sub["celltype"].value_counts()
        p = counts.to_numpy(np.float64) / counts.sum()
        entropy = float(-np.sum(p * np.log2(p + 1e-12)))
        rows.append({
            "bin": b,
            "n_cells": int(sub.shape[0]),
            "entropy": entropy,
            "dominant_celltype": counts.index[0],
            "dominant_fraction": float(counts.iloc[0] / counts.sum()),
        })
    out = pd.DataFrame(rows)
    return out, {
        "mean_spatial_celltype_entropy": float(np.nanmean(out["entropy"])) if not out.empty else np.nan,
        "mean_dominant_celltype_fraction": float(np.nanmean(out["dominant_fraction"])) if not out.empty else np.nan,
    }


# ---------------------------------------------------------------------
# Tumor vs normal region detection and niches
# ---------------------------------------------------------------------

def simple_signature_score(Xlog: pd.DataFrame, genes: list[str]) -> np.ndarray:
    present = [g for g in genes if g in Xlog.columns]
    if not present:
        return np.zeros(Xlog.shape[0], dtype=np.float32)
    Xz = (Xlog[present] - Xlog[present].mean(axis=0)) / (Xlog[present].std(axis=0) + 1e-6)
    return Xz.mean(axis=1).to_numpy(np.float32)


def tumor_region_analysis(Xlog: pd.DataFrame, assignments: pd.DataFrame, centroids: pd.DataFrame, tool_name: str, tumor_quantile: float = 0.75) -> tuple[pd.DataFrame, dict]:
    if Xlog.empty:
        return pd.DataFrame(), {"fraction_tumor_region_cells": np.nan, "tumor_region_score_mean": np.nan}

    tumor_score = simple_signature_score(Xlog, TUMOR_SIGNATURE)
    normal_score = simple_signature_score(Xlog, NORMAL_LUMINAL_SIGNATURE)
    caf_score = simple_signature_score(Xlog, CAF_SIGNATURE)
    immune_score = simple_signature_score(Xlog, IMMUNE_SIGNATURE)
    epithelial_score = simple_signature_score(Xlog, EPITHELIAL_SIGNATURE)

    # Tumor region = high tumor score relative to normal luminal score, especially in epithelial-like cells.
    tumor_region_score = tumor_score - 0.5 * normal_score + 0.25 * epithelial_score
    thr = np.nanquantile(tumor_region_score, tumor_quantile) if np.isfinite(tumor_region_score).any() else np.inf
    tumor_region = tumor_region_score >= thr

    out = pd.DataFrame({
        "tool": tool_name,
        "cell_id": Xlog.index.astype(np.int64),
        "tumor_score": tumor_score,
        "normal_luminal_score": normal_score,
        "caf_score": caf_score,
        "immune_score": immune_score,
        "epithelial_score": epithelial_score,
        "tumor_region_score": tumor_region_score,
        "tumor_region": tumor_region,
    })

    out = out.merge(
        assignments[["cell_id", "celltype", "cx", "cy", "cz"]],
        on="cell_id",
        how="left"
    )

    return out, {
        "fraction_tumor_region_cells": float(np.mean(tumor_region)),
        "tumor_region_score_mean": float(np.nanmean(tumor_region_score)),
        "tumor_vs_normal_score_separation": float(np.nanmean(tumor_score) - np.nanmean(normal_score)),
    }


def spatial_niche_analysis(tumor_df: pd.DataFrame, k: int, algorithm: str = "kd_tree") -> tuple[pd.DataFrame, dict]:
    if tumor_df.empty or tumor_df.shape[0] < 10:
        return pd.DataFrame(), {
            "caf_tumor_neighbor_fraction": np.nan,
            "immune_near_tumor_fraction": np.nan,
            "immune_exclusion_score": np.nan,
        }

    d = tumor_df.dropna(subset=["cx", "cy", "cz"]).copy()
    coords = d[["cx", "cy", "cz"]].to_numpy(np.float32)
    idx = build_spatial_knn(coords, k=k, algorithm=algorithm)
    if idx.size == 0:
        return pd.DataFrame(), {
            "caf_tumor_neighbor_fraction": np.nan,
            "immune_near_tumor_fraction": np.nan,
            "immune_exclusion_score": np.nan,
        }

    celltype = d["celltype"].fillna("Unknown").astype(str).to_numpy()
    tumor_region = d["tumor_region"].to_numpy(bool)
    caf_like = np.isin(celltype, ["Fibroblast_CAF", "Smooth_Muscle_Pericyte"])
    immune_like = np.isin(celltype, ["T_cell", "B_cell", "Myeloid_Macrophage", "Plasma"])

    tumor_idx = np.where(tumor_region)[0]
    non_tumor_idx = np.where(~tumor_region)[0]

    rows = []
    if tumor_idx.size > 0:
        tumor_neighbors = idx[tumor_idx].reshape(-1)
        caf_near_tumor = float(np.mean(caf_like[tumor_neighbors])) if tumor_neighbors.size else np.nan
        immune_near_tumor = float(np.mean(immune_like[tumor_neighbors])) if tumor_neighbors.size else np.nan
    else:
        caf_near_tumor = np.nan
        immune_near_tumor = np.nan

    if non_tumor_idx.size > 0:
        non_tumor_neighbors = idx[non_tumor_idx].reshape(-1)
        immune_near_non_tumor = float(np.mean(immune_like[non_tumor_neighbors])) if non_tumor_neighbors.size else np.nan
    else:
        immune_near_non_tumor = np.nan

    immune_exclusion = float(immune_near_non_tumor - immune_near_tumor) if np.isfinite(immune_near_non_tumor) and np.isfinite(immune_near_tumor) else np.nan

    rows.append({
        "n_tumor_region_cells": int(tumor_idx.size),
        "caf_tumor_neighbor_fraction": caf_near_tumor,
        "immune_near_tumor_fraction": immune_near_tumor,
        "immune_near_non_tumor_fraction": immune_near_non_tumor,
        "immune_exclusion_score": immune_exclusion,
    })

    out = pd.DataFrame(rows)
    return out, {
        "caf_tumor_neighbor_fraction": caf_near_tumor,
        "immune_near_tumor_fraction": immune_near_tumor,
        "immune_exclusion_score": immune_exclusion,
    }


# ---------------------------------------------------------------------
# Ligand-receptor
# ---------------------------------------------------------------------

def ligand_receptor_spatial_scores(Xlog: pd.DataFrame, assignments: pd.DataFrame, centroids: pd.DataFrame, lr_pairs: list[tuple[str, str]], k: int, algorithm: str = "kd_tree") -> tuple[pd.DataFrame, dict]:
    if Xlog.empty or assignments.empty:
        return pd.DataFrame(), {"mean_LR_neighbor_score": np.nan, "mean_LR_enrichment_over_global": np.nan, "n_detected_LR_pairs": 0}

    meta = assignments.set_index("cell_id").loc[Xlog.index]
    cent = centroids.set_index("cell_id").loc[Xlog.index]
    coords = cent[["cx", "cy", "cz"]].to_numpy(np.float32)
    idx = build_spatial_knn(coords, k=k, algorithm=algorithm)
    if idx.size == 0:
        return pd.DataFrame(), {"mean_LR_neighbor_score": np.nan, "mean_LR_enrichment_over_global": np.nan, "n_detected_LR_pairs": 0}

    genes = set(Xlog.columns)
    labels = meta["celltype"].astype(str).to_numpy()
    rows = []

    for lig, rec in lr_pairs:
        if lig not in genes or rec not in genes:
            continue

        lig_expr = Xlog[lig].to_numpy(np.float32)
        rec_expr = Xlog[rec].to_numpy(np.float32)
        neighbor_rec_mean = rec_expr[idx].mean(axis=1)
        lr_score_cell = lig_expr * neighbor_rec_mean
        global_expected = float(lig_expr.mean() * rec_expr.mean() + 1e-9)
        global_score = float(np.mean(lr_score_cell))
        enrichment = float(global_score / global_expected)

        for src_ct in sorted(set(labels) - {"Unknown"}):
            src_idx = labels == src_ct
            if src_idx.sum() < 3:
                continue
            nbr_labels = labels[idx[src_idx].reshape(-1)]
            receiver_ct = pd.Series(nbr_labels).value_counts().index[0] if nbr_labels.size else "NA"
            rows.append({
                "ligand": lig,
                "receptor": rec,
                "LR_pair": f"{lig}-{rec}",
                "source_celltype": src_ct,
                "dominant_neighbor_celltype": receiver_ct,
                "mean_LR_neighbor_score": float(np.mean(lr_score_cell[src_idx])),
                "global_LR_neighbor_score": global_score,
                "LR_enrichment_over_global": enrichment,
            })

    out = pd.DataFrame(rows)
    return out, {
        "mean_LR_neighbor_score": float(np.nanmean(out["mean_LR_neighbor_score"])) if not out.empty else np.nan,
        "mean_LR_enrichment_over_global": float(np.nanmean(out["LR_enrichment_over_global"])) if not out.empty else np.nan,
        "n_detected_LR_pairs": int(out["LR_pair"].nunique()) if not out.empty else 0,
    }


# ---------------------------------------------------------------------
# Per-tool evaluation
# ---------------------------------------------------------------------

def evaluate_tool(tool_name: str, path: str, args) -> dict:
    log("")
    log("=" * 88)
    log(f"[INFO] Prostate biological downstream evaluation: {tool_name}")
    log(f"[INFO] Input: {path}")
    log("=" * 88)

    with timed(f"{tool_name} | load assignments"):
        df_raw = normalize_assignment_schema(load_table(path), tool_name)
        n_cells_raw = df_raw["cell_id"].nunique()
        n_tx_raw = df_raw.shape[0]

    with timed(f"{tool_name} | harmonized cell filtering"):
        df = filter_cells_by_min_tx(df_raw, args.min_tx_cell)
        n_cells_filtered = df["cell_id"].nunique()
        n_tx_filtered = df.shape[0]

    log(f"[{tool_name}] Raw cells: {n_cells_raw:,} | filtered cells: {n_cells_filtered:,}")
    log(f"[{tool_name}] Raw tx: {n_tx_raw:,} | filtered tx: {n_tx_filtered:,}")

    with timed(f"{tool_name} | build matrix and centroids"):
        M = build_cell_gene_matrix(df)
        Xlog = log_normalize_cpm(M)
        cent = compute_centroids_and_qc(df)
        if not Xlog.empty and not cent.empty:
            cent = cent[cent["cell_id"].isin(Xlog.index)].set_index("cell_id").loc[Xlog.index].reset_index()

    empty_result = {
        "tool": tool_name,
        "summary": {
            "tool": tool_name,
            "n_cells_raw": int(n_cells_raw),
            "n_cells_filtered": int(n_cells_filtered),
            "n_tx_raw": int(n_tx_raw),
            "n_tx_filtered": int(n_tx_filtered),
        },
        "assignments": pd.DataFrame(),
        "marker_auc": pd.DataFrame(),
        "auto_markers": pd.DataFrame(),
        "dotplot": pd.DataFrame(),
        "composition": pd.DataFrame(),
        "contamination": pd.DataFrame(),
        "neighborhood": pd.DataFrame(),
        "lr": pd.DataFrame(),
        "entropy": pd.DataFrame(),
        "tumor_regions": pd.DataFrame(),
        "niches": pd.DataFrame(),
    }

    if Xlog.empty or cent.empty:
        return empty_result

    with timed(f"{tool_name} | AUCell signature scoring and cell-state assignment"):
        if args.scoring == "aucell":
            scores = aucell_score_table(M, MARKER_SETS, auc_top_frac=args.aucell_top_frac)
        elif args.scoring == "zscore":
            scores = marker_score_table_zscore(Xlog, MARKER_SETS)
        else:
            auc_scores = aucell_score_table(M, MARKER_SETS, auc_top_frac=args.aucell_top_frac)
            z_scores = marker_score_table_zscore(Xlog, MARKER_SETS)
            scores = 0.7 * auc_scores + 0.3 * ((z_scores - z_scores.min()) / (z_scores.max() - z_scores.min() + 1e-6))

        assignments = assign_celltypes(scores, min_margin=args.celltype_min_margin, min_score=args.celltype_min_score)

        log(f"[DEBUG BEFORE MERGE] assignments shape: {assignments.shape}")
        log(f"[DEBUG BEFORE MERGE] cent shape: {cent.shape}")
        log(f"[DEBUG BEFORE MERGE] assignments cell_ids: {assignments['cell_id'].nunique()}")
        log(f"[DEBUG BEFORE MERGE] cent cell_ids: {cent['cell_id'].nunique()}")
        # Ensure centroids are indexed correctly
        cent_indexed = cent.set_index("cell_id")

        # Align exactly with assignments
        cent_aligned = cent_indexed.loc[
            cent_indexed.index.intersection(assignments["cell_id"])
        ].reset_index()

        # Merge safely
        assignments = assignments.merge(
            cent_aligned[["cell_id", "cx", "cy", "cz"]],
            on="cell_id",
            how="left"
        )
        #
        log(f"[DEBUG AFTER MERGE] assignments shape: {assignments.shape}")
        log(f"[DEBUG AFTER MERGE] missing cx: {assignments['cx'].isna().sum()}")
        log(f"[DEBUG AFTER MERGE] missing cy: {assignments['cy'].isna().sum()}")
        log(f"[DEBUG AFTER MERGE] missing cz: {assignments['cz'].isna().sum()}")
        #
        if not {"cx", "cy", "cz"}.issubset(assignments.columns):
            raise RuntimeError(f"[{tool_name}] Missing centroid coordinates after merge.")
        #
        marker_auc_df, marker_auc_summary = signature_auroc_metrics(scores, assignments)
        dot = marker_dotplot(Xlog, assignments, MARKER_SETS, tool_name)

    with timed(f"{tool_name} | automatic marker discovery"):
        auto_markers, auto_marker_summary = discover_markers_auc(
            Xlog, assignments, tool_name, top_n=args.auto_marker_top_n, min_cells=args.auto_marker_min_cells
        )

    with timed(f"{tool_name} | tumor vs normal region scoring"):
        tumor_regions, tumor_summary = tumor_region_analysis(
            Xlog, assignments, cent, tool_name, tumor_quantile=args.tumor_region_quantile
        )

    with timed(f"{tool_name} | spatial niche analysis"):
        niches, niche_summary = spatial_niche_analysis(
            tumor_regions, k=args.niche_neighbor_k, algorithm=args.knn_algorithm
        )
        if not niches.empty:
            niches["tool"] = tool_name

    with timed(f"{tool_name} | contamination metrics"):
        contam_df, contam_summary = contamination_metrics(Xlog, assignments)
        if not contam_df.empty:
            contam_df["tool"] = tool_name

    with timed(f"{tool_name} | neighborhood enrichment"):
        neigh_df, neigh_summary = neighborhood_enrichment(assignments, cent, k=args.neighbor_k, seed=args.seed, algorithm=args.knn_algorithm)
        if not neigh_df.empty:
            neigh_df["tool"] = tool_name

    with timed(f"{tool_name} | spatial entropy/diversity"):
        entropy_df, entropy_summary = spatial_entropy(assignments, cent, bin_xy=args.bin_xy)
        if not entropy_df.empty:
            entropy_df["tool"] = tool_name

    with timed(f"{tool_name} | ligand-receptor spatial scores"):
        lr_df, lr_summary = ligand_receptor_spatial_scores(
            Xlog, assignments, cent, LR_PAIRS, k=args.lr_neighbor_k, algorithm=args.knn_algorithm
        )
        if not lr_df.empty:
            lr_df["tool"] = tool_name

    comp = (
        assignments["celltype"]
        .value_counts()
        .rename_axis("celltype")
        .reset_index(name="n_cells")
    )
    comp["fraction"] = comp["n_cells"] / comp["n_cells"].sum()
    comp["tool"] = tool_name

    summary = {
        "tool": tool_name,
        "n_cells_raw": int(n_cells_raw),
        "n_cells_filtered": int(n_cells_filtered),
        "n_tx_raw": int(n_tx_raw),
        "n_tx_filtered": int(n_tx_filtered),
        "fraction_cells_retained_after_QC": float(n_cells_filtered / max(1, n_cells_raw)),
        "mean_tx_per_cell_filtered": float(cent["n_transcripts"].mean()) if not cent.empty else np.nan,
        "mean_genes_per_cell_filtered": float(cent["n_genes"].mean()) if not cent.empty else np.nan,
        "fraction_unknown_celltype": float(np.mean(assignments["celltype"] == "Unknown")) if not assignments.empty else np.nan,
    }
    summary.update(marker_auc_summary)
    summary.update(auto_marker_summary)
    summary.update(tumor_summary)
    summary.update(niche_summary)
    summary.update(contam_summary)
    summary.update(neigh_summary)
    summary.update(entropy_summary)
    summary.update(lr_summary)

    assignments["tool"] = tool_name
    if not marker_auc_df.empty:
        marker_auc_df["tool"] = tool_name

    return {
        "tool": tool_name,
        "summary": summary,
        "assignments": assignments,
        "marker_auc": marker_auc_df,
        "auto_markers": auto_markers,
        "dotplot": dot,
        "composition": comp,
        "contamination": contam_df,
        "neighborhood": neigh_df,
        "lr": lr_df,
        "entropy": entropy_df,
        "tumor_regions": tumor_regions,
        "niches": niches,
    }


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def _bar(ax, df, xcol, ycol, title, ylabel="", lower_better=False):
    vals = pd.to_numeric(df[ycol], errors="coerce").to_numpy(np.float32)
    ax.bar(np.arange(df.shape[0]), vals)
    ax.set_xticks(np.arange(df.shape[0]), df[xcol].tolist(), rotation=20, ha="right")
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    if lower_better:
        ax.text(0.02, 0.95, "lower better", transform=ax.transAxes, va="top", fontsize=8)


def _downsample_plot_df(df: pd.DataFrame, max_points: int = 80000, seed: int = 0) -> pd.DataFrame:
    """Downsample large per-cell tables for readable and fast spatial plotting."""
    if df.empty or df.shape[0] <= max_points:
        return df.copy()
    return df.sample(n=max_points, random_state=seed).copy()


def _plot_spatial_categorical(ax, df: pd.DataFrame, label_col: str, title: str, max_points: int = 80000, seed: int = 0):
    d = df.dropna(subset=["cx", "cy"]).copy()
    if d.empty or label_col not in d.columns:
        ax.axis("off")
        ax.set_title(title + " (no data)")
        return

    d = _downsample_plot_df(d, max_points=max_points, seed=seed)
    labels = d[label_col].astype(str).fillna("NA")
    cats = sorted(labels.unique())
    code_map = {c: i for i, c in enumerate(cats)}
    colors = labels.map(code_map).to_numpy()

    sc = ax.scatter(
        d["cx"].to_numpy(),
        d["cy"].to_numpy(),
        c=colors,
        s=1.0,
        alpha=0.65,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()

    if len(cats) <= 14:
        handles = [
            plt.Line2D(
                [0], [0],
                marker="o",
                linestyle="",
                markersize=5,
                label=c,
                markerfacecolor=sc.cmap(sc.norm(code_map[c])),
                markeredgecolor="none",
            )
            for c in cats
        ]
        ax.legend(handles=handles, loc="upper right", fontsize=6, frameon=False)


def _plot_spatial_binary(ax, df: pd.DataFrame, bool_col: str, title: str, max_points: int = 80000, seed: int = 0):
    d = df.dropna(subset=["cx", "cy"]).copy()
    if d.empty or bool_col not in d.columns:
        ax.axis("off")
        ax.set_title(title + " (no data)")
        return

    d = _downsample_plot_df(d, max_points=max_points, seed=seed)
    vals = d[bool_col].astype(bool).to_numpy().astype(int)

    sc = ax.scatter(
        d["cx"].to_numpy(),
        d["cy"].to_numpy(),
        c=vals,
        s=1.0,
        alpha=0.65,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=5, label="non-tumor region",
                   markerfacecolor=sc.cmap(sc.norm(0)), markeredgecolor="none"),
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=5, label="tumor region",
                   markerfacecolor=sc.cmap(sc.norm(1)), markeredgecolor="none"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=6, frameon=False)


def _plot_spatial_continuous(ax, df: pd.DataFrame, value_col: str, title: str, max_points: int = 80000, seed: int = 0):
    d = df.dropna(subset=["cx", "cy"]).copy()
    if d.empty or value_col not in d.columns:
        ax.axis("off")
        ax.set_title(title + " (no data)")
        return

    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna(subset=[value_col])
    if d.empty:
        ax.axis("off")
        ax.set_title(title + " (no data)")
        return

    d = _downsample_plot_df(d, max_points=max_points, seed=seed)
    sc = ax.scatter(
        d["cx"].to_numpy(),
        d["cy"].to_numpy(),
        c=d[value_col].to_numpy(np.float32),
        s=1.0,
        alpha=0.65,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(value_col)


def make_report_pdf(
    out_pdf: str,
    summary: pd.DataFrame,
    composition: pd.DataFrame,
    dotplot: pd.DataFrame,
    neighborhood: pd.DataFrame,
    lr: pd.DataFrame,
    auto_markers: pd.DataFrame,
    niches: pd.DataFrame,
    tumor_regions: pd.DataFrame,
    assignments: pd.DataFrame,
    contamination: pd.DataFrame,
    entropy: pd.DataFrame,
    spatial_max_points: int = 80000,
    seed: int = 0,
):
    tools = ordered_tools_present(summary["tool"].tolist())

    with PdfPages(out_pdf) as pdf:
        # Page 1: summary metrics
        fig, axs = plt.subplots(2, 4, figsize=(16, 8))
        specs = [
            ("mean_marker_signature_AUROC", "Signature identity AUROC", "AUROC", False),
            ("mean_auto_marker_AUROC", "Auto-marker AUROC", "AUROC", False),
            ("mean_negative_marker_contamination", "Marker contamination", "ratio", True),
            ("same_type_neighbor_fraction", "Same-state neighbor fraction", "fraction", False),
            ("mean_spatial_celltype_entropy", "Spatial entropy", "entropy", None),
            ("caf_tumor_neighbor_fraction", "CAF near tumor", "fraction", False),
            ("immune_near_tumor_fraction", "Immune near tumor", "fraction", False),
            ("mean_LR_enrichment_over_global", "LR spatial enrichment", "enrichment", False),
        ]
        for ax, (col, title, ylabel, lower) in zip(axs.flat, specs):
            if col in summary.columns:
                _bar(ax, summary, "tool", col, title, ylabel or "", lower_better=bool(lower))
            else:
                ax.axis("off")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: cell-state composition
        if not composition.empty:
            comp = composition.copy()
            comp["tool"] = pd.Categorical(comp["tool"], categories=tools, ordered=True)
            pivot = comp.pivot_table(index="celltype", columns="tool", values="fraction", fill_value=0)
            pivot = pivot.reindex(columns=tools, fill_value=0)
            fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * pivot.shape[0])))
            bottom = np.zeros(len(tools))
            for ct in pivot.index:
                vals = pivot.loc[ct, tools].to_numpy()
                ax.bar(tools, vals, bottom=bottom, label=ct)
                bottom += vals
            ax.set_ylabel("fraction of cells")
            ax.set_title("AUCell-derived prostate/TME cell-state composition")
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # Page 3: spatial cell-state maps
        if not assignments.empty:
            for tool in tools:
                d = assignments[assignments["tool"].astype(str) == tool].copy()
                if d.empty:
                    continue
                fig, ax = plt.subplots(figsize=(7, 7))
                _plot_spatial_categorical(
                    ax,
                    d,
                    label_col="celltype",
                    title=f"{tool}: spatial map of AUCell-derived cell states",
                    max_points=spatial_max_points,
                    seed=seed,
                )
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        # Page 4: tumor-region maps and tumor-score maps
        if not tumor_regions.empty:
            for tool in tools:
                d = tumor_regions[tumor_regions["tool"].astype(str) == tool].copy()
                if d.empty:
                    continue
                fig, axs = plt.subplots(1, 2, figsize=(13, 6))
                _plot_spatial_binary(
                    axs[0],
                    d,
                    bool_col="tumor_region",
                    title=f"{tool}: inferred tumor-region map",
                    max_points=spatial_max_points,
                    seed=seed,
                )
                _plot_spatial_continuous(
                    axs[1],
                    d,
                    value_col="tumor_region_score",
                    title=f"{tool}: tumor-region score",
                    max_points=spatial_max_points,
                    seed=seed,
                )
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        # Page 5: spatial entropy and local dominance
        if not entropy.empty:
            fig, axs = plt.subplots(1, 2, figsize=(12, 4))
            if "mean_spatial_celltype_entropy" in summary.columns:
                _bar(axs[0], summary, "tool", "mean_spatial_celltype_entropy", "Mean spatial cell-state entropy", "entropy")
            else:
                axs[0].axis("off")
            if "mean_dominant_celltype_fraction" in summary.columns:
                _bar(axs[1], summary, "tool", "mean_dominant_celltype_fraction", "Mean dominant cell-state fraction", "fraction")
            else:
                axs[1].axis("off")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

            for tool in tools:
                d = entropy[entropy["tool"].astype(str) == tool].copy()
                if d.empty or "entropy" not in d.columns:
                    continue
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(pd.to_numeric(d["entropy"], errors="coerce").dropna(), bins=40, alpha=0.8)
                ax.set_title(f"{tool}: distribution of local cell-state entropy")
                ax.set_xlabel("spatial-bin entropy")
                ax.set_ylabel("number of bins")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        # Page 6: per-celltype negative-marker contamination
        if not contamination.empty:
            for tool in tools:
                d = contamination[contamination["tool"].astype(str) == tool].copy()
                if d.empty:
                    continue
                d = d.sort_values("negative_to_own_marker_ratio", ascending=False)
                fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * d.shape[0])))
                ax.barh(np.arange(d.shape[0]), d["negative_to_own_marker_ratio"])
                ax.set_yticks(np.arange(d.shape[0]), d["celltype"])
                ax.invert_yaxis()
                ax.set_xlabel("negative / own marker expression ratio")
                ax.set_title(f"{tool}: marker contamination by inferred cell state")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        # Page 7: marker dotplot
        if not dotplot.empty:
            top_genes = dotplot.groupby("gene")["avg_expr"].mean().sort_values(ascending=False).head(45).index.tolist()
            dp = dotplot[dotplot["gene"].isin(top_genes)].copy()
            tools_dot = ordered_tools_present(dp["tool"].unique())
            celltypes_dot = sorted(dp["celltype"].astype(str).unique())

            y_levels = []
            for t in tools_dot:
                for ct in celltypes_dot:
                    mask = (dp["tool"].astype(str) == t) & (dp["celltype"].astype(str) == ct)
                    if mask.any():
                        y_levels.append(f"{t} | {ct}")

            dp["tool_celltype"] = dp["tool"].astype(str) + " | " + dp["celltype"].astype(str)
            x_levels = top_genes
            y_map = {v: i for i, v in enumerate(y_levels)}
            x_map = {v: i for i, v in enumerate(x_levels)}

            fig, ax = plt.subplots(figsize=(15, max(5, 0.28 * len(y_levels))))
            sc = ax.scatter(
                dp["gene"].map(x_map),
                dp["tool_celltype"].map(y_map),
                s=np.clip(dp["pct_expr"], 1, 100) * 2.0,
                c=dp["avg_expr"],
                alpha=0.8,
            )
            ax.set_xticks(range(len(x_levels)), x_levels, rotation=90)
            ax.set_yticks(range(len(y_levels)), y_levels)
            ax.set_title("Prostate/TME marker dotplot summary")
            ax.set_xlabel("marker gene")
            ax.set_ylabel("tool | inferred cell state")
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label("average log-normalized expression")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # Page 4: automatic marker discovery
        if not auto_markers.empty:
            tools_auto = ordered_tools_present(auto_markers["tool"].unique())
            celltypes_auto = sorted(auto_markers["celltype"].astype(str).unique())

            top_auto = (
                auto_markers.sort_values(["tool", "celltype", "rank"])
                .groupby(["tool", "celltype"], sort=False)
                .head(5)
                .copy()
            )
            top_auto["tool"] = pd.Categorical(top_auto["tool"].astype(str), categories=tools_auto, ordered=True)
            top_auto["celltype"] = pd.Categorical(top_auto["celltype"].astype(str), categories=celltypes_auto, ordered=True)
            top_auto = top_auto.sort_values(["tool", "celltype", "rank"]).reset_index(drop=True)

            labels = top_auto["tool"].astype(str) + " | " + top_auto["celltype"].astype(str) + " | " + top_auto["gene"].astype(str)
            fig, ax = plt.subplots(figsize=(12, max(5, 0.18 * top_auto.shape[0])))
            ax.barh(np.arange(top_auto.shape[0]), top_auto["auroc"])
            ax.set_yticks(np.arange(top_auto.shape[0]), labels, fontsize=6)
            ax.invert_yaxis()
            ax.set_xlabel("gene AUROC")
            ax.set_title("Top data-driven markers per inferred cell state")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # Page 5: neighborhood heatmaps
        if not neighborhood.empty:
            for tool in tools:
                d = neighborhood[neighborhood["tool"] == tool]
                if d.empty:
                    continue
                mat = d.pivot_table(index="source_celltype", columns="neighbor_celltype", values="log2_enrichment", fill_value=0)
                fig, ax = plt.subplots(figsize=(8, 7))
                im = ax.imshow(mat.to_numpy(), aspect="auto")
                ax.set_xticks(np.arange(mat.shape[1]), mat.columns, rotation=90)
                ax.set_yticks(np.arange(mat.shape[0]), mat.index)
                ax.set_title(f"{tool}: prostate/TME neighborhood enrichment")
                cbar = fig.colorbar(im, ax=ax)
                cbar.set_label("log2 observed / expected")
                fig.tight_layout()
                pdf.savefig(fig)
                plt.close(fig)

        # Page 6: tumor spatial niche metrics
        if not niches.empty:
            fig, axs = plt.subplots(1, 3, figsize=(14, 4))
            for ax, col, title in zip(
                axs,
                ["caf_tumor_neighbor_fraction", "immune_near_tumor_fraction", "immune_exclusion_score"],
                ["CAF near tumor", "Immune near tumor", "Immune exclusion"]
            ):
                if col in summary.columns:
                    _bar(ax, summary, "tool", col, title)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # Page 7: LR pairs
        if not lr.empty:
            tools_lr = ordered_tools_present(lr["tool"].unique())
            top_lr = (
                lr.groupby(["tool", "LR_pair"], as_index=False, sort=False)["LR_enrichment_over_global"]
                .mean()
                .sort_values("LR_enrichment_over_global", ascending=False)
                .groupby("tool", sort=False)
                .head(10)
                .copy()
            )
            top_lr["tool"] = pd.Categorical(top_lr["tool"].astype(str), categories=tools_lr, ordered=True)
            top_lr = top_lr.sort_values(["tool", "LR_enrichment_over_global"], ascending=[True, False]).reset_index(drop=True)
            labels = top_lr["tool"].astype(str) + " | " + top_lr["LR_pair"].astype(str)
            fig, ax = plt.subplots(figsize=(12, max(5, 0.25 * top_lr.shape[0])))
            ax.barh(np.arange(top_lr.shape[0]), top_lr["LR_enrichment_over_global"])
            ax.set_yticks(np.arange(top_lr.shape[0]), labels)
            ax.invert_yaxis()
            ax.set_xlabel("LR enrichment over global")
            ax.set_title("Top prostate/TME spatial ligand-receptor proximity signals")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # Page 8: summary table
        show_cols = [
            "tool",
            "n_cells_filtered",
            "fraction_cells_retained_after_QC",
            "mean_tx_per_cell_filtered",
            "mean_genes_per_cell_filtered",
            "fraction_unknown_celltype",
            "mean_marker_signature_AUROC",
            "mean_auto_marker_AUROC",
            "mean_negative_marker_contamination",
            "same_type_neighbor_fraction",
            "mean_spatial_celltype_entropy",
            "mean_dominant_celltype_fraction",
            "caf_tumor_neighbor_fraction",
            "immune_near_tumor_fraction",
            "immune_exclusion_score",
            "mean_LR_enrichment_over_global",
        ]
        show_cols = [c for c in show_cols if c in summary.columns]
        tab = summary[show_cols].copy()
        for c in tab.columns:
            if c != "tool":
                tab[c] = pd.to_numeric(tab[c], errors="coerce").round(4)

        fig, ax = plt.subplots(figsize=(16, 5))
        ax.axis("off")
        table = ax.table(
            cellText=tab.drop(columns=["tool"]).values,
            rowLabels=tab["tool"],
            colLabels=tab.columns[1:],
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.2)
        ax.set_title("Prostate biological downstream summary")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_tool_arg(items):
    out = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Each --tool must be name=path, got: {item}")
        name, path = item.split("=", 1)
        out.append((name.strip(), path.strip()))
    return sorted(out, key=lambda x: preferred_tool_sort_key(x[0]))


def main():
    ap = argparse.ArgumentParser(description="Prostate cancer biological downstream evaluation across segmentation tools.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tool", action="append", required=True, help="name=/path/to/transcript_assignments.parquet")

    ap.add_argument("--min_tx_cell", type=int, default=35,
                    help="Apply identical minimum transcript-per-cell filter to all tools. Use 0 to disable.")

    ap.add_argument("--scoring", default="aucell", choices=["aucell", "zscore", "hybrid"],
                    help="Cell-state signature scoring method.")
    ap.add_argument("--aucell_top_frac", type=float, default=0.15,
                    help="Fraction of genes considered top-ranked for AUCell-like scoring.")
    ap.add_argument("--celltype_min_margin", type=float, default=0.05,
                    help="Minimum difference between best and second-best signature score.")
    ap.add_argument("--celltype_min_score", type=float, default=0.05,
                    help="Minimum best score for assigning a cell state.")

    ap.add_argument("--auto_marker_top_n", type=int, default=10)
    ap.add_argument("--auto_marker_min_cells", type=int, default=10)

    ap.add_argument("--neighbor_k", type=int, default=10)
    ap.add_argument("--lr_neighbor_k", type=int, default=10)
    ap.add_argument("--niche_neighbor_k", type=int, default=15)
    ap.add_argument("--knn_algorithm", default="kd_tree", choices=["auto", "kd_tree", "ball_tree", "brute"])
    ap.add_argument("--bin_xy", type=float, default=250.0)

    ap.add_argument("--tumor_region_quantile", type=float, default=0.75,
                    help="Top quantile of tumor-region score labeled as tumor-region cells.")

    ap.add_argument("--spatial_max_points", type=int, default=80000,
                    help="Maximum cells plotted per spatial map page after downsampling.")

    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tools = parse_tool_arg(args.tool)

    log(f"[INFO] Output directory: {args.out_dir}")
    log(f"[INFO] Tools: {[x[0] for x in tools]}")
    log(f"[INFO] Harmonized min transcript filter: {args.min_tx_cell}")
    log(f"[INFO] Scoring method: {args.scoring}")

    results = []
    t0 = time.time()
    for name, path in tools:
        results.append(evaluate_tool(name, path, args))

    summary = pd.DataFrame([r["summary"] for r in results]).sort_values("tool", key=lambda s: s.map(preferred_tool_sort_key)).reset_index(drop=True)

    def concat(key):
        vals = [r[key] for r in results if not r[key].empty]
        return pd.concat(vals, ignore_index=True) if vals else pd.DataFrame()

    assignments = concat("assignments")
    marker_auc = concat("marker_auc")
    auto_markers = concat("auto_markers")
    dotplot = concat("dotplot")
    composition = concat("composition")
    contamination = concat("contamination")
    neighborhood = concat("neighborhood")
    lr = concat("lr")
    entropy = concat("entropy")
    tumor_regions = concat("tumor_regions")
    niches = concat("niches")

    # Save outputs
    summary.to_csv(os.path.join(args.out_dir, "biological_downstream_summary.csv"), index=False)
    if not assignments.empty:
        assignments.to_csv(os.path.join(args.out_dir, "per_tool_celltype_assignments.csv"), index=False)
    if not marker_auc.empty:
        marker_auc.to_csv(os.path.join(args.out_dir, "per_tool_marker_auroc.csv"), index=False)
    if not auto_markers.empty:
        auto_markers.to_csv(os.path.join(args.out_dir, "per_tool_auto_markers.csv"), index=False)
    if not dotplot.empty:
        dotplot.to_csv(os.path.join(args.out_dir, "per_tool_marker_dotplot.csv"), index=False)
    if not composition.empty:
        composition.to_csv(os.path.join(args.out_dir, "per_tool_celltype_composition.csv"), index=False)
    if not contamination.empty:
        contamination.to_csv(os.path.join(args.out_dir, "per_tool_negative_marker_contamination.csv"), index=False)
    if not neighborhood.empty:
        neighborhood.to_csv(os.path.join(args.out_dir, "per_tool_neighborhood_enrichment.csv"), index=False)
    if not lr.empty:
        lr.to_csv(os.path.join(args.out_dir, "per_tool_ligand_receptor.csv"), index=False)
    if not entropy.empty:
        entropy.to_csv(os.path.join(args.out_dir, "per_tool_spatial_entropy.csv"), index=False)
    if not tumor_regions.empty:
        tumor_regions.to_csv(os.path.join(args.out_dir, "per_tool_tumor_regions.csv"), index=False)
    if not niches.empty:
        niches.to_csv(os.path.join(args.out_dir, "per_tool_spatial_niches.csv"), index=False)

    pdf_path = os.path.join(args.out_dir, "biological_downstream_report.pdf")
    make_report_pdf(
        pdf_path,
        summary,
        composition,
        dotplot,
        neighborhood,
        lr,
        auto_markers,
        niches,
        tumor_regions,
        assignments,
        contamination,
        entropy,
        spatial_max_points=args.spatial_max_points,
        seed=args.seed,
    )

    with open(os.path.join(args.out_dir, "biological_downstream_run_info.json"), "w") as f:
        json.dump({
            "tools": [{"name": n, "path": os.path.abspath(p)} for n, p in tools],
            "params": vars(args),
            "marker_sets": MARKER_SETS,
            "negative_marker_sets": NEGATIVE_MARKER_SETS,
            "tumor_signature": TUMOR_SIGNATURE,
            "normal_luminal_signature": NORMAL_LUMINAL_SIGNATURE,
            "caf_signature": CAF_SIGNATURE,
            "immune_signature": IMMUNE_SIGNATURE,
            "ligand_receptor_pairs": LR_PAIRS,
            "note": "All metrics are computed from assignment outputs. If --min_tx_cell > 0, the same QC threshold is applied to all tools. Cell states are marker-signature based, not ground-truth labels."
        }, f, indent=2)

    log("")
    log(f"[INFO] Done in {(time.time() - t0)/60:.2f} minutes")
    log("[INFO] Saved:")
    for fn in [
        "biological_downstream_summary.csv",
        "biological_downstream_report.pdf",
        "biological_downstream_run_info.json",
    ]:
        log(f" - {os.path.join(args.out_dir, fn)}")


if __name__ == "__main__":
    main()
