#!/usr/bin/env python3
"""
DOWNSTREAM_MODEL_EVALUATION.py

Publication-ready downstream comparison across segmentation / assignment tools for
3D spatial transcriptomics, with evaluation across multiple fixed cluster counts k.

Best-final visualization choice in this version
-----------------------------------------------
1) 3D plot:
   - one point per cell
   - uses global cell centroids (cx, cy, cz)

2) 2D real-slice plots:
   - a cell appears in every real slice where it has transcripts
   - x,y position is the slice-specific centroid of that cell in that slice
   - this avoids repeating the exact same global centroid across slices

3) Quantitative benchmarking remains unchanged:
   - PCA + KMeans for clustering
   - kNN only for spatial evaluation metrics
   - biological completeness penalty
   - Moran's I summaries

4) Outputs are split into multiple PDFs.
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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans


def log(msg: str):
    print(msg, flush=True)


@contextmanager
def timed(msg: str):
    t0 = time.time()
    log(f"[START] {msg}")
    try:
        yield
    finally:
        dt = time.time() - t0
        log(f"[DONE ] {msg} | {dt:.1f}s")


CELL_ID_CANDIDATES = [
    "cell_id", "global_cell_id", "cell", "cellID", "segmentation", "assignment",
    "instance_id", "object_id", "cell_index", "label"
]
GENE_CANDIDATES = ["gene", "feature_name", "gene_name", "target"]
X_CANDIDATES = ["x", "global_x", "x_location", "xcoord", "X"]
Y_CANDIDATES = ["y", "global_y", "y_location", "ycoord", "Y"]
Z_CANDIDATES = ["z", "global_z", "z_global", "z_location", "zcoord", "Z"]


def preferred_tool_sort_key(name: str):
    order = {"our_model": 0, "baysor": 1, "proseg": 2}
    return (order.get(name, 999), name)


def load_table(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def first_present(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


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

    if "count" not in df.columns:
        df["count"] = 1.0
    if "cell_id" not in df.columns:
        raise ValueError(f"[{tool_name}] No cell_id-like column found. Tried: {CELL_ID_CANDIDATES}")

    df["x"] = pd.to_numeric(df["x"], errors="coerce").astype(np.float32)
    df["y"] = pd.to_numeric(df["y"], errors="coerce").astype(np.float32)
    df["z"] = pd.to_numeric(df["z"], errors="coerce").astype(np.float32)
    df["gene"] = df["gene"].astype(str)
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(1.0).astype(np.float32)
    df["cell_id"] = pd.to_numeric(df["cell_id"], errors="coerce").fillna(0).astype(np.int64)

    df = df[np.isfinite(df["x"]) & np.isfinite(df["y"]) & np.isfinite(df["z"])].copy()
    df["tool"] = tool_name
    return df


def build_cell_gene_matrix(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["cell_id"] > 0].copy()
    if d.empty:
        return pd.DataFrame()
    M = (
        d.groupby(["cell_id", "gene"], as_index=False)["count"]
        .sum()
        .pivot(index="cell_id", columns="gene", values="count")
        .fillna(0.0)
        .astype(np.float32)
    )
    M.index = M.index.astype(np.int64)
    M = M.sort_index(axis=0).sort_index(axis=1)
    return M


def compute_cell_stats(df: pd.DataFrame, tool_name: str):
    d = df[df["cell_id"] > 0].copy()
    if d.empty:
        empty = pd.DataFrame(columns=["cell_id", "n_transcripts", "n_genes", "cx", "cy", "cz"])
        return empty, {
            "tool": tool_name,
            "n_cells": 0,
            "n_assigned_transcripts": 0,
            "mean_tx_per_cell": np.nan,
            "median_tx_per_cell": np.nan,
            "mean_genes_per_cell": np.nan,
            "median_genes_per_cell": np.nan,
            "assigned_fraction": np.nan,
        }

    grp = d.groupby("cell_id", as_index=False)
    cell_stats = grp.agg(
        n_transcripts=("count", "sum"),
        cx=("x", "mean"),
        cy=("y", "mean"),
        cz=("z", "mean"),
    )
    genes_per_cell = d.groupby("cell_id")["gene"].nunique().rename("n_genes").reset_index()
    cell_stats = cell_stats.merge(genes_per_cell, on="cell_id", how="left")

    summ = {
        "tool": tool_name,
        "n_cells": int(cell_stats.shape[0]),
        "n_assigned_transcripts": int(d.shape[0]),
        "mean_tx_per_cell": float(cell_stats["n_transcripts"].mean()),
        "median_tx_per_cell": float(cell_stats["n_transcripts"].median()),
        "mean_genes_per_cell": float(cell_stats["n_genes"].mean()),
        "median_genes_per_cell": float(cell_stats["n_genes"].median()),
        "assigned_fraction": float(d.shape[0] / max(1, df.shape[0])),
    }
    return cell_stats, summ


def preprocess_matrix(M: pd.DataFrame, seed: int = 0):
    X = M.to_numpy(np.float32)
    X = normalize(X, norm="l1", axis=1)
    X = np.log1p(1e4 * X)
    n_comp = max(2, min(30, X.shape[0] - 1, X.shape[1] - 1))
    Xp = PCA(n_components=n_comp, random_state=seed).fit_transform(X)
    return X, Xp


def cluster_cells_fixed_k(M: pd.DataFrame, k: int, seed: int = 0):
    X_norm, Xp = preprocess_matrix(M, seed=seed)
    k_eff = max(2, min(int(k), max(2, Xp.shape[0] - 1)))
    labels = KMeans(n_clusters=k_eff, n_init=10, random_state=seed).fit_predict(Xp).astype(np.int32)
    return X_norm, Xp, labels, k_eff


def clustering_stability_fixed_k(
    M: pd.DataFrame,
    k: int,
    seed: int = 0,
    n_boot: int = 8,
    frac_cells: float = 0.8,
    tool_name: str | None = None,
) -> float:
    if M.shape[0] < max(20, k + 2) or M.shape[1] < 2:
        return np.nan

    rng = np.random.default_rng(seed)
    n = M.shape[0]
    m = max(k + 2, int(frac_cells * n))
    subsets = []
    assignments = []

    for b in range(n_boot):
        if tool_name is not None:
            log(f"[{tool_name}] Stability bootstrap {b+1}/{n_boot} for k={k}")
        idx = np.sort(rng.choice(n, size=m, replace=False))
        Mb = M.iloc[idx]
        _, _, lab, _ = cluster_cells_fixed_k(Mb, k=k, seed=seed + b)
        subsets.append(idx)
        assignments.append(lab)

    amis = []
    for i in range(n_boot):
        for j in range(i + 1, n_boot):
            inter, ii, jj = np.intersect1d(subsets[i], subsets[j], return_indices=True)
            if inter.size < max(10, k):
                continue
            amis.append(adjusted_mutual_info_score(assignments[i][ii], assignments[j][jj]))
    return float(np.mean(amis)) if amis else np.nan


def compute_biological_penalty(mean_tx_per_cell: float, mean_genes_per_cell: float, ref_tx: float, ref_genes: float) -> float:
    if not np.isfinite(mean_tx_per_cell) or not np.isfinite(mean_genes_per_cell):
        return np.nan
    if ref_tx <= 0 or ref_genes <= 0:
        return np.nan
    tx_term = min(1.0, float(mean_tx_per_cell) / float(ref_tx))
    genes_term = min(1.0, float(mean_genes_per_cell) / float(ref_genes))
    return float(np.sqrt(tx_term * genes_term))


def _binary_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if y_true.min() == y_true.max():
        return np.nan
    try:
        return float(roc_auc_score(y_true, scores))
    except Exception:
        return np.nan


def marker_separability_publication_ready(M: pd.DataFrame, labels: np.ndarray, top_per_cluster: int = 5):
    X = M.to_numpy(np.float32)
    genes = np.asarray(M.columns.astype(str))
    rows = []
    cluster_auc_scores = []
    cluster_logfc_scores = []

    for cl in np.unique(labels):
        in_cl = labels == cl
        out_cl = ~in_cl
        n_in = int(in_cl.sum())
        n_out = int(out_cl.sum())
        if n_in < 3 or n_out < 3:
            continue

        y = in_cl.astype(np.int8)
        mean_in = X[in_cl].mean(axis=0)
        mean_out = X[out_cl].mean(axis=0)
        logfc = np.log2((mean_in + 1e-3) / (mean_out + 1e-3))

        aucs = np.empty(X.shape[1], dtype=np.float32)
        for gi in range(X.shape[1]):
            aucs[gi] = _binary_auc(y, X[:, gi])

        order = np.lexsort((-logfc, -aucs))
        top_idx = order[:top_per_cluster]

        valid_top_aucs = []
        valid_top_logfc = []
        for gi in top_idx:
            rows.append({
                "cluster": int(cl),
                "gene": str(genes[gi]),
                "auroc": float(aucs[gi]),
                "logFC": float(logfc[gi]),
                "mean_in": float(mean_in[gi]),
                "mean_out": float(mean_out[gi]),
                "n_in": int(n_in),
                "n_out": int(n_out),
            })
            if np.isfinite(aucs[gi]):
                valid_top_aucs.append(float(aucs[gi]))
            if np.isfinite(logfc[gi]):
                valid_top_logfc.append(float(logfc[gi]))

        if valid_top_aucs:
            cluster_auc_scores.append(float(np.mean(valid_top_aucs)))
        if valid_top_logfc:
            cluster_logfc_scores.append(float(np.mean(valid_top_logfc)))

    out = pd.DataFrame(rows)
    mean_top_auc = float(np.mean(cluster_auc_scores)) if cluster_auc_scores else np.nan
    mean_top_logfc = float(np.mean(cluster_logfc_scores)) if cluster_logfc_scores else np.nan
    return out, mean_top_auc, mean_top_logfc


def _build_knn_indices(coords: np.ndarray, k: int = 8, algorithm: str = "auto") -> np.ndarray:
    n = coords.shape[0]
    if n < max(3, k + 1):
        return np.empty((0, 0), dtype=np.int64)
    nn = NearestNeighbors(n_neighbors=min(k + 1, n), algorithm=algorithm)
    nn.fit(coords)
    indices = nn.kneighbors(coords, return_distance=False)
    if indices.shape[1] > 1:
        indices = indices[:, 1:]
    else:
        indices = np.empty((n, 0), dtype=np.int64)
    return indices


def spatial_knn_purity(coords: np.ndarray, labels: np.ndarray, k: int = 8, algorithm: str = "auto") -> float:
    nn = _build_knn_indices(coords, k=k, algorithm=algorithm)
    if nn.size == 0:
        return np.nan
    return float(np.mean((labels[nn] == labels[:, None]).astype(np.float32)))


def same_cluster_neighbor_enrichment(coords: np.ndarray, labels: np.ndarray, k: int = 8, seed: int = 0, algorithm: str = "auto") -> float:
    nn = _build_knn_indices(coords, k=k, algorithm=algorithm)
    if nn.size == 0:
        return np.nan
    observed = float(np.mean((labels[nn] == labels[:, None]).astype(np.float32)))
    rng = np.random.default_rng(seed)
    rand = []
    for _ in range(20):
        perm = rng.permutation(labels)
        rand.append(float(np.mean((perm[nn] == perm[:, None]).astype(np.float32))))
    return float(observed - np.nanmean(rand))


def make_binned_gene_map(df_gene: pd.DataFrame, bin_xy: float) -> np.ndarray:
    x = df_gene["x"].to_numpy(np.float32)
    y = df_gene["y"].to_numpy(np.float32)
    c = df_gene["count"].to_numpy(np.float32)
    bx = (x // float(bin_xy)).astype(np.int32)
    by = (y // float(bin_xy)).astype(np.int32)

    if bx.size == 0:
        return np.zeros((1, 1), dtype=np.float32)

    W = int(bx.max()) + 1
    H = int(by.max()) + 1
    grid = np.zeros((H, W), dtype=np.float32)
    np.add.at(grid, (by, bx), c)
    return grid


def morans_I_2d(grid: np.ndarray) -> float:
    x = np.asarray(grid, np.float64)
    if x.size < 4:
        return np.nan
    xbar = float(np.mean(x))
    d = x - xbar
    denom = np.sum(d * d)
    if denom <= 0:
        return np.nan

    num = 0.0
    W = 0.0
    a = d[:, :-1]
    b = d[:, 1:]
    num += np.sum(a * b)
    W += a.size

    a = d[:-1, :]
    b = d[1:, :]
    num += np.sum(a * b)
    W += a.size

    n = x.size
    if W <= 0:
        return np.nan
    return float((n / W) * (num / (denom + 1e-12)))


def compute_svg_metrics(df: pd.DataFrame, tool_name: str, top_genes: int = 200, min_tx: int = 100, bin_xy: float = 20.0):
    gc = df.groupby("gene")["count"].sum().sort_values(ascending=False)
    genes = [g for g, c in gc.items() if float(c) >= float(min_tx)][:int(top_genes)]

    rows = []
    n_genes = len(genes)
    for ii, g in enumerate(genes, start=1):
        if ii == 1 or ii == n_genes or ii % 25 == 0:
            log(f"[{tool_name}] Moran's I gene {ii}/{n_genes}")
        dfg = df[df["gene"] == g]
        if dfg.shape[0] < 5:
            continue
        grid = make_binned_gene_map(dfg, bin_xy=bin_xy)
        I = morans_I_2d(grid)
        rows.append({
            "tool": tool_name,
            "gene": g,
            "n_transcripts": int(dfg.shape[0]),
            "moransI": float(I),
        })

    out = pd.DataFrame(rows).sort_values("moransI", ascending=False).reset_index(drop=True)
    top10 = out.head(10)
    top25 = out.head(25)
    top50 = out.head(50)
    summ = {
        "tool": tool_name,
        "mean_moransI_all": float(np.nanmean(out["moransI"])) if not out.empty else np.nan,
        "median_moransI_all": float(np.nanmedian(out["moransI"])) if not out.empty else np.nan,
        "top10_mean_moransI": float(np.nanmean(top10["moransI"])) if not top10.empty else np.nan,
        "top25_mean_moransI": float(np.nanmean(top25["moransI"])) if not top25.empty else np.nan,
        "top50_mean_moransI": float(np.nanmean(top50["moransI"])) if not top50.empty else np.nan,
    }
    return out, summ


def parse_k_values(k_values_str: str) -> list[int]:
    vals = []
    for x in k_values_str.split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(int(x))
    vals = sorted(set(v for v in vals if v >= 2))
    if not vals:
        raise ValueError("No valid k values parsed from --k_values")
    return vals


def evaluate_tool(tool_name: str, path: str, args, k_values: list[int], ref_tx: float, ref_genes: float):
    log("")
    log("=" * 88)
    log(f"[INFO] Processing tool: {tool_name}")
    log(f"[INFO] Input path: {path}")
    log("=" * 88)

    with timed(f"{tool_name} | load and normalize assignments"):
        df = normalize_assignment_schema(load_table(path), tool_name)

    n_total = int(df.shape[0])
    n_assigned = int((df["cell_id"] > 0).sum())
    n_unassigned = int((df["cell_id"] <= 0).sum())
    n_genes = int(df["gene"].nunique())
    log(f"[{tool_name}] Loaded transcripts: {n_total:,}")
    log(f"[{tool_name}] Assigned transcripts: {n_assigned:,}")
    log(f"[{tool_name}] Unassigned/background transcripts: {n_unassigned:,}")
    log(f"[{tool_name}] Unique genes: {n_genes:,}")

    with timed(f"{tool_name} | compute cell statistics"):
        cell_stats_df, basic = compute_cell_stats(df, tool_name)
    log(f"[{tool_name}] Cells after assignment filtering: {basic['n_cells']:,}")

    with timed(f"{tool_name} | build cell x gene matrix"):
        M = build_cell_gene_matrix(df)
    log(f"[{tool_name}] Matrix shape: {M.shape[0]:,} cells x {M.shape[1]:,} genes")

    result = {
        "tool": tool_name,
        "path": os.path.abspath(path),
        "df": df,
        "cell_stats_df": cell_stats_df,
        "cell_metrics": basic,
        "matrix": M,
        "cluster_markers": pd.DataFrame(),
        "svg_df": pd.DataFrame(),
        "summary_metrics": {},
        "plot_payload": {},
        "k_metrics": pd.DataFrame(),
    }

    base_summary = dict(basic)
    base_summary.update({
        "n_matrix_cells": int(M.shape[0]),
        "n_matrix_genes": int(M.shape[1]),
        "biological_penalty": compute_biological_penalty(
            basic["mean_tx_per_cell"], basic["mean_genes_per_cell"], ref_tx, ref_genes
        ),
    })

    if M.empty or M.shape[0] < 20 or M.shape[1] < 2:
        log(f"[{tool_name}] Matrix too small for clustering-heavy downstream analyses.")
        result["summary_metrics"] = base_summary
        return result

    k_rows = []
    best_payload = None
    best_score = -np.inf
    chosen_marker_df = pd.DataFrame()

    cent = cell_stats_df[cell_stats_df["cell_id"].isin(M.index)].copy()
    cent = cent.set_index("cell_id").loc[M.index].reset_index()
    coords = cent[["cx", "cy", "cz"]].to_numpy(np.float32)

    penalty = compute_biological_penalty(
        basic["mean_tx_per_cell"], basic["mean_genes_per_cell"], ref_tx, ref_genes
    )

    for k in k_values:
        if M.shape[0] < k + 2:
            log(f"[{tool_name}] Skipping k={k} because number of cells is too small.")
            continue

        with timed(f"{tool_name} | fixed-k clustering metrics for k={k}"):
            _, Xp, labels, k_eff = cluster_cells_fixed_k(M, k=k, seed=args.seed)
            marker_df, marker_auc, marker_logfc = marker_separability_publication_ready(
                M, labels, top_per_cluster=args.top_markers_per_cluster
            )
            stab = clustering_stability_fixed_k(
                M, k=k_eff, seed=args.seed, n_boot=args.n_boot,
                frac_cells=args.frac_cells, tool_name=tool_name
            )
            weighted_stab = float(stab * penalty) if np.isfinite(stab) and np.isfinite(penalty) else np.nan
            purity = spatial_knn_purity(coords, labels, k=args.neighbor_k, algorithm=args.knn_algorithm)
            enrich = same_cluster_neighbor_enrichment(coords, labels, k=args.neighbor_k, seed=args.seed, algorithm=args.knn_algorithm)

        log(
            f"[{tool_name}] k={k_eff} | stability={stab:.4f} | weighted_stability={weighted_stab:.4f} | "
            f"marker_auc={marker_auc:.4f} | marker_logfc={marker_logfc:.4f} | purity={purity:.4f} | enrich={enrich:.4f}"
        )

        k_rows.append({
            "tool": tool_name,
            "k_requested": int(k),
            "k_used": int(k_eff),
            "clustering_stability_AMI": float(stab),
            "weighted_clustering_stability": float(weighted_stab),
            "biological_penalty": float(penalty) if np.isfinite(penalty) else np.nan,
            "marker_separability_auroc": float(marker_auc),
            "marker_separability_logfc": float(marker_logfc),
            "spatial_knn_purity": float(purity),
            "same_cluster_neighbor_enrichment": float(enrich),
        })

        score = np.nan_to_num(weighted_stab, nan=-1.0) + 0.5 * np.nan_to_num(marker_auc, nan=-1.0)
        if score > best_score or int(k_eff) == int(args.plot_k):
            best_score = score if int(k_eff) != int(args.plot_k) else 1e9
            best_payload = {
                "Xp": Xp[:, :2].copy(),
                "labels": labels.copy(),
                "coords_xyz": cent[["cx", "cy", "cz"]].to_numpy(np.float32),
                "cell_ids": np.asarray(M.index),
                "k_used": int(k_eff),
            }
            chosen_marker_df = marker_df.assign(tool=tool_name, k=int(k_eff))

    k_metrics = pd.DataFrame(k_rows)
    result["k_metrics"] = k_metrics

    with timed(f"{tool_name} | Moran's I / SVG metrics"):
        svg_df, svg_summ = compute_svg_metrics(
            df=df[df["cell_id"] > 0].copy(),
            tool_name=tool_name,
            top_genes=args.top_genes_svg,
            min_tx=args.min_tx_svg,
            bin_xy=args.bin_xy,
        )

    result["svg_df"] = svg_df
    result["cluster_markers"] = chosen_marker_df
    if best_payload is not None:
        result["plot_payload"] = best_payload

    summary = dict(base_summary)
    summary.update(svg_summ)
    if not k_metrics.empty:
        summary.update({
            "mean_stability_over_k": float(np.nanmean(k_metrics["clustering_stability_AMI"])),
            "best_stability_over_k": float(np.nanmax(k_metrics["clustering_stability_AMI"])),
            "mean_weighted_stability_over_k": float(np.nanmean(k_metrics["weighted_clustering_stability"])),
            "best_weighted_stability_over_k": float(np.nanmax(k_metrics["weighted_clustering_stability"])),
            "mean_marker_auroc_over_k": float(np.nanmean(k_metrics["marker_separability_auroc"])),
            "best_marker_auroc_over_k": float(np.nanmax(k_metrics["marker_separability_auroc"])),
            "mean_marker_logfc_over_k": float(np.nanmean(k_metrics["marker_separability_logfc"])),
            "best_marker_logfc_over_k": float(np.nanmax(k_metrics["marker_separability_logfc"])),
            "mean_spatial_purity_over_k": float(np.nanmean(k_metrics["spatial_knn_purity"])),
            "best_spatial_purity_over_k": float(np.nanmax(k_metrics["spatial_knn_purity"])),
            "mean_neighbor_enrichment_over_k": float(np.nanmean(k_metrics["same_cluster_neighbor_enrichment"])),
            "best_neighbor_enrichment_over_k": float(np.nanmax(k_metrics["same_cluster_neighbor_enrichment"])),
            "plot_k_used": int(result["plot_payload"].get("k_used", -1)) if result["plot_payload"] else np.nan,
        })
    result["summary_metrics"] = summary

    log(f"[INFO] Finished tool: {tool_name}")
    return result


def _set_equal_3d_axes(ax, xyz: np.ndarray):
    if xyz.size == 0:
        return
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    xmid = 0.5 * (x.min() + x.max())
    ymid = 0.5 * (y.min() + y.max())
    zmid = 0.5 * (z.min() + z.max())
    radius = 0.5 * max(x.max() - x.min(), y.max() - y.min(), z.max() - z.min(), 1e-6)
    ax.set_xlim(xmid - radius, xmid + radius)
    ax.set_ylim(ymid - radius, ymid + radius)
    ax.set_zlim(zmid - radius, zmid + radius)


def infer_real_slice_values(results: list[dict], requested_slice_ids: list[int] | None = None) -> np.ndarray:
    z_sets = []
    for r in results:
        d = r.get("df", None)
        if d is None or d.empty:
            continue
        zvals = np.sort(d["z"].dropna().unique().astype(np.float32))
        if zvals.size > 0:
            z_sets.append(zvals)

    if not z_sets:
        return np.array([], dtype=np.float32)

    zvals = np.unique(np.concatenate(z_sets)).astype(np.float32)
    zvals = np.sort(zvals)

    if requested_slice_ids is None:
        return zvals

    rounded = np.round(zvals).astype(int)
    if np.array_equal(zvals, rounded.astype(np.float32)):
        keep = [z for z in zvals if int(round(float(z))) in requested_slice_ids]
        return np.array(keep, dtype=np.float32)

    valid_idx = [i for i in requested_slice_ids if 0 <= i < zvals.size]
    return zvals[valid_idx].astype(np.float32)


def build_cell_slice_specific_centroids(r: dict, slice_zvals: np.ndarray) -> pd.DataFrame:
    """
    Build one-row-per-(cell,slice) plotting table using slice-specific centroids.

    For each transcript:
    - assign to nearest requested real slice
    For each (cell_id, slice):
    - compute mean x,y within that slice
    Then attach the cell's cluster label from the main clustering payload.
    """
    payload = r.get("plot_payload", {})
    if not payload:
        return pd.DataFrame(columns=["cell_id", "slice_index", "z_plot", "x_slice", "y_slice", "cluster"])

    cell_ids = np.asarray(payload.get("cell_ids", []))
    labels = np.asarray(payload.get("labels", []))
    if cell_ids.size == 0 or labels.size == 0 or slice_zvals.size == 0:
        return pd.DataFrame(columns=["cell_id", "slice_index", "z_plot", "x_slice", "y_slice", "cluster"])

    cell_cluster = pd.DataFrame({
        "cell_id": cell_ids.astype(np.int64),
        "cluster": labels.astype(np.int32),
    })

    d = r["df"].copy()
    d = d[d["cell_id"] > 0].copy()
    if d.empty:
        return pd.DataFrame(columns=["cell_id", "slice_index", "z_plot", "x_slice", "y_slice", "cluster"])

    zvals = d["z"].to_numpy(np.float32)
    nearest_idx = np.argmin(np.abs(zvals[:, None] - slice_zvals[None, :]), axis=1).astype(np.int32)
    d["slice_index"] = nearest_idx
    d["z_plot"] = slice_zvals[nearest_idx]

    grouped = (
        d.groupby(["cell_id", "slice_index", "z_plot"], as_index=False)
        .agg(
            x_slice=("x", "mean"),
            y_slice=("y", "mean"),
            n_tx=("count", "sum"),
        )
    )

    out = grouped.merge(cell_cluster, on="cell_id", how="inner")
    return out


def save_summary_barplots_pdf(out_path: str, metrics_df: pd.DataFrame):
    tools = metrics_df["tool"].tolist()
    with PdfPages(out_path) as pdf:
        fig, axs = plt.subplots(2, 3, figsize=(12, 8))
        bar_metrics = [
            ("mean_tx_per_cell", "Mean transcripts per cell"),
            ("mean_genes_per_cell", "Mean genes per cell"),
            ("mean_weighted_stability_over_k", "Mean weighted AMI across k"),
            ("best_marker_auroc_over_k", "Best marker AUROC across k"),
            ("mean_spatial_purity_over_k", "Mean spatial purity across k"),
            ("top10_mean_moransI", "Top-10 mean Moran's I"),
        ]
        for ax, (col, title) in zip(axs.flat, bar_metrics):
            vals = metrics_df[col].to_numpy(np.float32)
            ax.bar(np.arange(len(tools)), vals)
            ax.set_xticks(np.arange(len(tools)), tools, rotation=20, ha="right")
            ax.set_title(title)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def save_k_curves_pdf(out_path: str, tools: list[str], k_metrics_all: pd.DataFrame):
    with PdfPages(out_path) as pdf:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))
        line_metrics = [
            ("weighted_clustering_stability", "Weighted AMI vs k"),
            ("marker_separability_auroc", "Marker AUROC vs k"),
            ("spatial_knn_purity", "Spatial purity vs k"),
            ("same_cluster_neighbor_enrichment", "Neighbor enrichment vs k"),
        ]
        for ax, (col, title) in zip(axs.flat, line_metrics):
            for tool in tools:
                d = k_metrics_all[k_metrics_all["tool"] == tool].sort_values("k_used")
                if not d.empty:
                    ax.plot(d["k_used"], d[col], marker="o", label=tool)
            ax.set_title(title)
            ax.set_xlabel("k")
            ax.set_ylabel(col)
        axs[0, 0].legend(loc="best")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def save_pca_panels_pdf(out_path: str, results: list[dict]):
    with PdfPages(out_path) as pdf:
        fig = plt.figure(figsize=(10, 3.6 * len(results)))
        nrows = len(results)
        for i, r in enumerate(results):
            ax = fig.add_subplot(nrows, 1, i + 1)
            payload = r["plot_payload"]
            if payload:
                Xp = payload["Xp"]
                labels = payload["labels"]
                k_used = payload.get("k_used", "?")
                ax.scatter(Xp[:, 0], Xp[:, 1], c=labels, s=8, alpha=0.7, rasterized=True)
                ax.set_title(f"{r['tool']}: PCA (k={k_used})")
                ax.set_xlabel("PC1")
                ax.set_ylabel("PC2")
            else:
                ax.axis("off")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def save_cells_3d_centroids_pdf(
    out_path: str,
    results: list[dict],
    point_size: float,
    alpha: float,
    elev: float,
    azim: float,
):
    desired_tools = ["our_model", "baysor", "proseg"]
    tool_to_result = {r["tool"]: r for r in results}
    available_tools = [t for t in desired_tools if t in tool_to_result]
    if not available_tools:
        return

    with PdfPages(out_path) as pdf:
        fig = plt.figure(figsize=(11, 4 * len(available_tools)))
        for i, tool in enumerate(available_tools):
            ax = fig.add_subplot(len(available_tools), 1, i + 1, projection="3d")
            payload = tool_to_result[tool].get("plot_payload", {})
            if not payload:
                ax.set_axis_off()
                continue

            coords_xyz = np.asarray(payload["coords_xyz"], dtype=np.float32)
            labels = np.asarray(payload["labels"])
            if coords_xyz.size == 0:
                ax.set_axis_off()
                continue

            ax.scatter(
                coords_xyz[:, 0],
                coords_xyz[:, 1],
                coords_xyz[:, 2],
                c=labels,
                s=point_size,
                alpha=alpha,
                depthshade=False,
                linewidths=0,
                rasterized=True,
            )
            ax.view_init(elev=elev, azim=azim)
            _set_equal_3d_axes(ax, coords_xyz)
            k_used = payload.get("k_used", "?")
            ax.set_title(f"{tool}: 3D cell centroids (k={k_used})")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def save_cells_2d_real_slices_pdf(
    out_path: str,
    results: list[dict],
    slice_ids: list[int],
    alpha: float,
    point_size: float,
):
    desired_tools = ["baysor", "proseg", "our_model"]
    tool_to_result = {r["tool"]: r for r in results}
    available_tools = [t for t in desired_tools if t in tool_to_result]
    if not available_tools:
        return

    slice_zvals = infer_real_slice_values([tool_to_result[t] for t in available_tools], requested_slice_ids=slice_ids)
    if slice_zvals.size == 0:
        return

    per_tool_tables = {}
    xy_all = []
    for tool in available_tools:
        d = build_cell_slice_specific_centroids(tool_to_result[tool], slice_zvals)
        per_tool_tables[tool] = d
        if not d.empty:
            xy_all.append(d[["x_slice", "y_slice"]].to_numpy(np.float32))

    if not xy_all:
        return

    xy_all = np.vstack(xy_all)
    xmin, ymin = np.nanmin(xy_all, axis=0)
    xmax, ymax = np.nanmax(xy_all, axis=0)
    dx = max(1e-6, xmax - xmin)
    dy = max(1e-6, ymax - ymin)
    padx = 0.03 * dx
    pady = 0.03 * dy

    nrows = len(slice_zvals)
    ncols = len(available_tools)

    with PdfPages(out_path) as pdf:
        fig, axs = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.7 * nrows), squeeze=False)

        for c, tool in enumerate(available_tools):
            d = per_tool_tables[tool]

            for rr, zval in enumerate(slice_zvals):
                ax = axs[rr, c]
                ds = d[d["slice_index"] == rr]

                if not ds.empty:
                    ax.scatter(
                        ds["x_slice"].to_numpy(np.float32),
                        ds["y_slice"].to_numpy(np.float32),
                        c=ds["cluster"].to_numpy(),
                        s=point_size,
                        alpha=alpha,
                        linewidths=0,
                        rasterized=True,
                    )
                else:
                    ax.text(0.5, 0.5, "no cells", ha="center", va="center", transform=ax.transAxes, fontsize=9)

                ax.set_xlim(xmin - padx, xmax + padx)
                ax.set_ylim(ymin - pady, ymax + pady)
                ax.set_aspect("equal", adjustable="box")

                if rr == 0:
                    ax.set_title(tool, fontsize=12)

                if c == 0:
                    ax.set_ylabel(f"slice {slice_ids[rr]}\nz={zval:g}", fontsize=10)
                else:
                    ax.set_yticklabels([])

                if rr == nrows - 1:
                    ax.set_xlabel("x")
                else:
                    ax.set_xticklabels([])

        fig.suptitle("Real physical 2D slices — cells with slice-specific centroids", fontsize=14, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.99])
        pdf.savefig(fig)
        plt.close(fig)


def save_moransI_pdf(out_path: str, metrics_df: pd.DataFrame, results: list[dict]):
    tools = metrics_df["tool"].tolist()
    with PdfPages(out_path) as pdf:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        topk_cols = ["top10_mean_moransI", "top25_mean_moransI", "top50_mean_moransI"]
        topk_titles = ["Top-10", "Top-25", "Top-50"]
        x = np.arange(len(topk_cols))
        width = 0.22
        for j, tool in enumerate(tools):
            row = metrics_df.loc[metrics_df["tool"] == tool].iloc[0]
            vals = [row[c] for c in topk_cols]
            axs[0].bar(x + (j - (len(tools) - 1) / 2) * width, vals, width=width, label=tool)
        axs[0].set_xticks(x, topk_titles)
        axs[0].set_ylabel("mean Moran's I")
        axs[0].set_title("Biologically informative Moran's I")
        axs[0].legend(loc="best")

        for r in results:
            sdf = r["svg_df"]
            if not sdf.empty:
                vals = sdf.head(50)["moransI"].to_numpy(np.float32)
                axs[1].hist(vals, bins=20, alpha=0.45, label=r["tool"])
        axs[1].set_title("Distribution of Moran's I across top-50 genes")
        axs[1].set_xlabel("Moran's I")
        axs[1].set_ylabel("genes")
        axs[1].legend(loc="best")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def save_summary_table_pdf(out_path: str, metrics_df: pd.DataFrame):
    show_cols = [
        "tool", "n_cells", "assigned_fraction", "mean_tx_per_cell", "mean_genes_per_cell",
        "mean_weighted_stability_over_k", "best_marker_auroc_over_k",
        "mean_spatial_purity_over_k", "best_neighbor_enrichment_over_k",
        "top10_mean_moransI", "top25_mean_moransI", "top50_mean_moransI",
    ]
    with PdfPages(out_path) as pdf:
        fig = plt.figure(figsize=(14, 5))
        ax = fig.add_subplot(111)
        ax.axis("off")
        disp = metrics_df[show_cols].copy()
        tb = ax.table(
            cellText=np.round(disp.drop(columns=["tool"]).to_numpy(np.float64), 4),
            rowLabels=disp["tool"].tolist(),
            colLabels=disp.columns[1:].tolist(),
            loc="center",
        )
        tb.auto_set_font_size(False)
        tb.set_fontsize(8)
        tb.scale(1, 1.2)
        ax.set_title("Tool comparison summary", fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def parse_tool_arg(items):
    out = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"Each --tool must be name=path, got: {item}")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Invalid --tool entry: {item}")
        out.append((name, path))
    return out


def parse_real_slices(s: str) -> list[int]:
    vals = []
    for x in s.split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(int(x))
    vals = sorted(set(vals))
    if not vals:
        raise ValueError("No valid values parsed from --real_slices")
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True, type=str)
    ap.add_argument("--tool", action="append", required=True, help="Tool input in the form name=/path/to/assignments.parquet . Use multiple times.")
    ap.add_argument("--k_values", type=str, default="8,12,16,20")
    ap.add_argument("--plot_k", type=int, default=12)
    ap.add_argument("--top_genes_svg", type=int, default=200)
    ap.add_argument("--min_tx_svg", type=int, default=100)
    ap.add_argument("--bin_xy", type=float, default=20.0)
    ap.add_argument("--neighbor_k", type=int, default=8)
    ap.add_argument("--knn_algorithm", type=str, default="kd_tree", choices=["auto", "ball_tree", "kd_tree", "brute"])
    ap.add_argument("--top_markers_per_cluster", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=8)
    ap.add_argument("--frac_cells", type=float, default=0.8)
    ap.add_argument("--spatial_point_size", type=float, default=1.5)
    ap.add_argument("--spatial_alpha", type=float, default=0.35)
    ap.add_argument("--spatial_elev", type=float, default=24.0)
    ap.add_argument("--spatial_azim", type=float, default=38.0)
    ap.add_argument("--real_slices", type=str, default="0,1,2,3,4,5,6")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tools = parse_tool_arg(args.tool)
    tools = sorted(tools, key=lambda kv: preferred_tool_sort_key(kv[0]))
    k_values = parse_k_values(args.k_values)
    real_slice_ids = parse_real_slices(args.real_slices)

    log(f"[INFO] Output directory: {args.out_dir}")
    log(f"[INFO] Number of tools to compare: {len(tools)}")
    log(f"[INFO] Fixed k values: {k_values}")
    log(f"[INFO] Preferred plot k: {args.plot_k}")
    log(f"[INFO] Spatial kNN algorithm: {args.knn_algorithm}")
    log(f"[INFO] Real slices requested: {real_slice_ids}")

    basic_summaries = []
    for name, path in tools:
        df = normalize_assignment_schema(load_table(path), name)
        _, basic = compute_cell_stats(df, name)
        basic_summaries.append(basic)
    basic_df = pd.DataFrame(basic_summaries)
    ref_tx = float(np.nanmax(basic_df["mean_tx_per_cell"])) if not basic_df.empty else 1.0
    ref_genes = float(np.nanmax(basic_df["mean_genes_per_cell"])) if not basic_df.empty else 1.0
    log(f"[INFO] Biological penalty reference tx/cell: {ref_tx:.4f}")
    log(f"[INFO] Biological penalty reference genes/cell: {ref_genes:.4f}")

    results = []
    total_t0 = time.time()
    for ii, (name, path) in enumerate(tools, start=1):
        log("")
        log(f"[INFO] ===== Tool {ii}/{len(tools)} =====")
        results.append(evaluate_tool(name, path, args, k_values, ref_tx=ref_tx, ref_genes=ref_genes))

    results = sorted(results, key=lambda r: preferred_tool_sort_key(r["tool"]))

    with timed("assemble outputs / tables"):
        metrics_df = pd.DataFrame([r["summary_metrics"] for r in results]).sort_values(
            "tool", key=lambda s: s.map(preferred_tool_sort_key)
        ).reset_index(drop=True)

        svg_all = pd.concat(
            [r["svg_df"] for r in results if not r["svg_df"].empty],
            ignore_index=True
        ) if any(not r["svg_df"].empty for r in results) else pd.DataFrame()

        markers_all = pd.concat(
            [r["cluster_markers"] for r in results if not r["cluster_markers"].empty],
            ignore_index=True
        ) if any(not r["cluster_markers"].empty for r in results) else pd.DataFrame()

        cell_stats_all = pd.concat(
            [r["cell_stats_df"].assign(tool=r["tool"]) for r in results if not r["cell_stats_df"].empty],
            ignore_index=True
        ) if any(not r["cell_stats_df"].empty for r in results) else pd.DataFrame()

        k_metrics_all = pd.concat(
            [r["k_metrics"] for r in results if not r["k_metrics"].empty],
            ignore_index=True
        ) if any(not r["k_metrics"].empty for r in results) else pd.DataFrame()

        if not svg_all.empty:
            svg_all = svg_all.sort_values("tool", key=lambda s: s.map(preferred_tool_sort_key)).reset_index(drop=True)
        if not markers_all.empty:
            markers_all = markers_all.sort_values("tool", key=lambda s: s.map(preferred_tool_sort_key)).reset_index(drop=True)
        if not cell_stats_all.empty:
            cell_stats_all = cell_stats_all.sort_values("tool", key=lambda s: s.map(preferred_tool_sort_key)).reset_index(drop=True)
        if not k_metrics_all.empty:
            k_metrics_all = k_metrics_all.sort_values(
                ["tool", "k_used"],
                key=lambda s: s.map(preferred_tool_sort_key) if s.name == "tool" else s
            ).reset_index(drop=True)

    with timed("write CSV outputs"):
        metrics_df.to_csv(os.path.join(args.out_dir, "per_tool_metrics.csv"), index=False)
        if not svg_all.empty:
            svg_all.to_csv(os.path.join(args.out_dir, "per_tool_svg.csv"), index=False)
        if not markers_all.empty:
            markers_all.to_csv(os.path.join(args.out_dir, "per_tool_cluster_markers.csv"), index=False)
        if not cell_stats_all.empty:
            cell_stats_all.to_csv(os.path.join(args.out_dir, "per_tool_cell_stats.csv"), index=False)
        if not k_metrics_all.empty:
            k_metrics_all.to_csv(os.path.join(args.out_dir, "per_tool_k_metrics.csv"), index=False)

        score_cols = [
            "assigned_fraction", "mean_tx_per_cell", "mean_genes_per_cell",
            "mean_weighted_stability_over_k", "best_marker_auroc_over_k",
            "mean_spatial_purity_over_k", "best_neighbor_enrichment_over_k",
            "top10_mean_moransI", "top25_mean_moransI", "top50_mean_moransI",
        ]
        comp = metrics_df[["tool"] + score_cols].copy()
        for c in score_cols:
            comp[f"rank_{c}"] = comp[c].rank(ascending=False, method="average")
        comp["mean_rank"] = comp[[f"rank_{c}" for c in score_cols]].mean(axis=1)
        comp.to_csv(os.path.join(args.out_dir, "comparison_summary.csv"), index=False)

    with timed("render split PDF reports"):
        save_summary_barplots_pdf(
            os.path.join(args.out_dir, "01_summary_barplots.pdf"),
            metrics_df,
        )

        if not k_metrics_all.empty:
            save_k_curves_pdf(
                os.path.join(args.out_dir, "02_k_curves.pdf"),
                metrics_df["tool"].tolist(),
                k_metrics_all,
            )

        save_pca_panels_pdf(
            os.path.join(args.out_dir, "03_pca_panels.pdf"),
            results,
        )

        save_cells_3d_centroids_pdf(
            os.path.join(args.out_dir, "04_cells_3d_centroids.pdf"),
            results,
            point_size=max(0.5, args.spatial_point_size),
            alpha=args.spatial_alpha,
            elev=args.spatial_elev,
            azim=args.spatial_azim,
        )

        save_cells_2d_real_slices_pdf(
            os.path.join(args.out_dir, "05_cells_2d_real_slices.pdf"),
            results,
            slice_ids=real_slice_ids,
            alpha=args.spatial_alpha,
            point_size=max(0.5, args.spatial_point_size),
        )

        save_moransI_pdf(
            os.path.join(args.out_dir, "06_moransI.pdf"),
            metrics_df,
            results,
        )

        save_summary_table_pdf(
            os.path.join(args.out_dir, "07_summary_table.pdf"),
            metrics_df,
        )

    with timed("write run metadata"):
        with open(os.path.join(args.out_dir, "run_info.json"), "w") as f:
            json.dump({
                "tools": [{"name": n, "path": os.path.abspath(p)} for n, p in tools],
                "params": {
                    "k_values": k_values,
                    "plot_k": args.plot_k,
                    "top_genes_svg": args.top_genes_svg,
                    "min_tx_svg": args.min_tx_svg,
                    "bin_xy": args.bin_xy,
                    "neighbor_k": args.neighbor_k,
                    "knn_algorithm": args.knn_algorithm,
                    "top_markers_per_cluster": args.top_markers_per_cluster,
                    "n_boot": args.n_boot,
                    "frac_cells": args.frac_cells,
                    "spatial_point_size": args.spatial_point_size,
                    "spatial_alpha": args.spatial_alpha,
                    "spatial_elev": args.spatial_elev,
                    "spatial_azim": args.spatial_azim,
                    "real_slices": real_slice_ids,
                    "seed": args.seed,
                    "penalty_ref_tx": ref_tx,
                    "penalty_ref_genes": ref_genes,
                    "plotting_mode_3d": "global_cell_centroids",
                    "plotting_mode_2d": "cell_presence_in_each_slice_with_slice_specific_centroids",
                },
                "pdf_outputs": [
                    "01_summary_barplots.pdf",
                    "02_k_curves.pdf",
                    "03_pca_panels.pdf",
                    "04_cells_3d_centroids.pdf",
                    "05_cells_2d_real_slices.pdf",
                    "06_moransI.pdf",
                    "07_summary_table.pdf",
                ]
            }, f, indent=2)

    total_dt = time.time() - total_t0
    log("")
    log(f"[INFO] All done in {total_dt/60.0:.2f} minutes")
    log("Saved:")
    saved_paths = [
        os.path.join(args.out_dir, "per_tool_metrics.csv"),
        os.path.join(args.out_dir, "comparison_summary.csv"),
        os.path.join(args.out_dir, "01_summary_barplots.pdf"),
        os.path.join(args.out_dir, "02_k_curves.pdf"),
        os.path.join(args.out_dir, "03_pca_panels.pdf"),
        os.path.join(args.out_dir, "04_cells_3d_centroids.pdf"),
        os.path.join(args.out_dir, "05_cells_2d_real_slices.pdf"),
        os.path.join(args.out_dir, "06_moransI.pdf"),
        os.path.join(args.out_dir, "07_summary_table.pdf"),
        os.path.join(args.out_dir, "run_info.json"),
    ]
    for p in saved_paths:
        if os.path.exists(p):
            log(f" - {p}")
    if 'svg_all' in locals() and not svg_all.empty:
        log(f" - {os.path.join(args.out_dir, 'per_tool_svg.csv')}")
    if 'markers_all' in locals() and not markers_all.empty:
        log(f" - {os.path.join(args.out_dir, 'per_tool_cluster_markers.csv')}")
    if 'cell_stats_all' in locals() and not cell_stats_all.empty:
        log(f" - {os.path.join(args.out_dir, 'per_tool_cell_stats.csv')}")
    if 'k_metrics_all' in locals() and not k_metrics_all.empty:
        log(f" - {os.path.join(args.out_dir, 'per_tool_k_metrics.csv')}")


if __name__ == "__main__":
    main()