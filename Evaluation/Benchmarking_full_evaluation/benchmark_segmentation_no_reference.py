#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy.spatial import cKDTree


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _col_as_series(df: pd.DataFrame, name: str) -> pd.Series:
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


def load_raw_transcripts(raw_path: str, key_decimals: int) -> pd.DataFrame:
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
        raise ValueError("RAW transcripts missing gene")

    tx["x"] = pd.to_numeric(_col_as_series(tx, "x"), errors="raise").astype("float32")
    tx["y"] = pd.to_numeric(_col_as_series(tx, "y"), errors="raise").astype("float32")
    tx["z"] = pd.to_numeric(_col_as_series(tx, "z"), errors="raise").astype("float32")
    tx["gene"] = _col_as_series(tx, "gene").astype(str)
    tx["tx_key"] = make_tx_key(tx, decimals=key_decimals)
    return tx


def load_assignments(path: str, key_decimals: int, cell_col: str = "global_cell_id") -> pd.DataFrame:
    df = pd.read_parquet(path)

    needed = {"x", "y", "z", "gene", cell_col}
    miss = needed - set(df.columns)
    if miss:
        raise ValueError(f"{path} missing columns {miss}. Columns={list(df.columns)}")

    df = df[["x", "y", "z", "gene", cell_col]].copy()
    df["x"] = pd.to_numeric(df["x"], errors="coerce").astype("float32")
    df["y"] = pd.to_numeric(df["y"], errors="coerce").astype("float32")
    df["z"] = pd.to_numeric(df["z"], errors="coerce").astype("float32")
    df["gene"] = df["gene"].astype(str)
    df[cell_col] = pd.to_numeric(df[cell_col], errors="coerce").astype("Int64")
    df = df.dropna(subset=[cell_col]).copy()
    df[cell_col] = df[cell_col].astype(np.int64)
    df = df[df[cell_col] > 0].copy()
    df["tx_key"] = make_tx_key(df, decimals=key_decimals)
    return df


def build_cell_gene_counts(assign_df: pd.DataFrame, *, cell_col: str = "global_cell_id") -> pd.DataFrame:
    return (
        assign_df.groupby([cell_col, "gene"], sort=False)
        .size()
        .rename("count")
        .reset_index()
    )


def build_binary_cell_gene_matrix(cell_gene_df: pd.DataFrame, *, cell_col: str = "global_cell_id") -> pd.DataFrame:
    if len(cell_gene_df) == 0:
        return pd.DataFrame()

    present = cell_gene_df.copy()
    present["present"] = present["count"] > 0
    present = present[present["present"]].copy()

    tab = (
        present.assign(v=1)
        .pivot_table(index=cell_col, columns="gene", values="v", fill_value=0, aggfunc="max")
        .astype(np.uint8)
    )
    return tab


def basic_assignment_metrics(
    assign_df: pd.DataFrame,
    raw_n_tx: int,
    *,
    cell_col: str = "global_cell_id",
    low_tx_threshold: int = 10,
) -> dict:
    assigned_pct = 100.0 * len(assign_df) / max(raw_n_tx, 1)

    per_cell = (
        assign_df.groupby(cell_col, sort=False)
        .agg(n_transcripts=("gene", "size"),
             n_genes=("gene", "nunique"))
        .reset_index()
    )

    if len(per_cell) == 0:
        return {
            "assigned_pct": assigned_pct,
            "n_cells": 0,
            "median_tx_per_cell": np.nan,
            "median_genes_per_cell": np.nan,
            "low_tx_frac": np.nan,
        }

    return {
        "assigned_pct": assigned_pct,
        "n_cells": int(len(per_cell)),
        "median_tx_per_cell": float(per_cell["n_transcripts"].median()),
        "median_genes_per_cell": float(per_cell["n_genes"].median()),
        "low_tx_frac": float((per_cell["n_transcripts"] < int(low_tx_threshold)).mean()),
    }


# ------------------------------------------------------------
# Suspicious pairs
# ------------------------------------------------------------
def pooled_mutual_exclusivity_pairs(
    binary_mats: List[pd.DataFrame],
    *,
    min_prevalence: float = 0.01,
    max_prevalence: float = 0.40,
    max_pairs: int = 5000,
) -> pd.DataFrame:
    mats = [m for m in binary_mats if len(m) > 0]
    if not mats:
        return pd.DataFrame(columns=["gene_i", "gene_j", "observed", "expected", "oe_ratio"])

    all_genes = sorted(set().union(*[set(m.columns) for m in mats]))
    mats2 = [m.reindex(columns=all_genes, fill_value=0) for m in mats]
    pooled = pd.concat(mats2, axis=0, ignore_index=True).astype(np.uint8)

    prev = pooled.mean(axis=0)
    keep_genes = prev[(prev >= float(min_prevalence)) & (prev <= float(max_prevalence))].index.tolist()
    if len(keep_genes) < 2:
        return pd.DataFrame(columns=["gene_i", "gene_j", "observed", "expected", "oe_ratio"])

    X = pooled[keep_genes].to_numpy(dtype=np.uint8)
    n = X.shape[0]
    co = X.T @ X
    p = X.mean(axis=0)
    expected = np.outer(p, p) * n

    rows = []
    for i in range(len(keep_genes)):
        for j in range(i + 1, len(keep_genes)):
            obs = float(co[i, j])
            exp = float(expected[i, j])
            if exp <= 1e-12:
                continue
            rows.append({
                "gene_i": keep_genes[i],
                "gene_j": keep_genes[j],
                "observed": obs,
                "expected": exp,
                "oe_ratio": obs / exp,
            })

    if not rows:
        return pd.DataFrame(columns=["gene_i", "gene_j", "observed", "expected", "oe_ratio"])

    pairs = pd.DataFrame(rows).sort_values("oe_ratio", ascending=True).reset_index(drop=True)
    return pairs.iloc[: int(min(max_pairs, len(pairs)))].copy()


def suspicious_pair_coexpression_distribution(
    binary_mat: pd.DataFrame,
    suspicious_pairs: pd.DataFrame,
) -> np.ndarray:
    if len(binary_mat) == 0 or len(suspicious_pairs) == 0:
        return np.array([], dtype=np.float64)

    genes = set(binary_mat.columns)
    prev = binary_mat.mean(axis=0)
    n = len(binary_mat)

    vals = []
    for _, r in suspicious_pairs.iterrows():
        gi = str(r["gene_i"])
        gj = str(r["gene_j"])
        if gi not in genes or gj not in genes:
            continue
        xi = binary_mat[gi].to_numpy(dtype=np.uint8)
        xj = binary_mat[gj].to_numpy(dtype=np.uint8)
        obs = float((xi & xj).sum())
        exp = float(prev[gi] * prev[gj] * n)
        vals.append(obs / max(exp, 1e-8))
    return np.asarray(vals, dtype=np.float64)


def _pair_probability_maps(binary_mats: List[pd.DataFrame], suspicious_pairs: pd.DataFrame) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float]]:
    mats = [m for m in binary_mats if len(m) > 0]
    if not mats:
        return {}, {}

    all_genes = sorted(set().union(*[set(m.columns) for m in mats]))
    mats2 = [m.reindex(columns=all_genes, fill_value=0) for m in mats]
    pooled = pd.concat(mats2, axis=0, ignore_index=True).astype(np.uint8)
    p_gene_s = pooled.mean(axis=0)
    p_gene = {str(g): float(p_gene_s[g]) for g in p_gene_s.index}

    p_pair = {}
    for _, r in suspicious_pairs.iterrows():
        gi = str(r["gene_i"])
        gj = str(r["gene_j"])
        val = p_gene.get(gi, 0.0) * p_gene.get(gj, 0.0)
        p_pair[(gi, gj)] = val
        p_pair[(gj, gi)] = val
    return p_gene, p_pair


# ------------------------------------------------------------
# Program graph
# ------------------------------------------------------------
def compute_program_labels(binary_mat: pd.DataFrame, suspicious_pairs: pd.DataFrame) -> Dict[str, str]:
    genes = list(binary_mat.columns)
    parent = {g: g for g in genes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, r in suspicious_pairs.iterrows():
        gi = str(r["gene_i"])
        gj = str(r["gene_j"])
        if gi in parent and gj in parent:
            union(gi, gj)

    return {g: find(g) for g in genes}


# ------------------------------------------------------------
# Fixed metrics
# ------------------------------------------------------------
def hybrid_cell_score_per_cell(
    cell_gene_df: pd.DataFrame,
    suspicious_pairs: pd.DataFrame,
    p_pair: Dict[Tuple[str, str], float],
    *,
    cell_col: str = "global_cell_id",
    expected_floor: float = 1e-3,
) -> pd.DataFrame:
    out_cols = [cell_col, "hybrid_score", "n_genes_present", "n_present_suspicious_pairs", "expected_suspicious_pairs"]
    if len(cell_gene_df) == 0 or len(suspicious_pairs) == 0:
        return pd.DataFrame(columns=out_cols)

    tab = build_binary_cell_gene_matrix(cell_gene_df, cell_col=cell_col)
    if len(tab) == 0:
        return pd.DataFrame(columns=out_cols)

    suspicious_pairs = suspicious_pairs[
        suspicious_pairs["gene_i"].isin(tab.columns) & suspicious_pairs["gene_j"].isin(tab.columns)
    ].copy()
    if len(suspicious_pairs) == 0:
        return pd.DataFrame(columns=out_cols)

    pair_list = list(zip(suspicious_pairs["gene_i"].astype(str), suspicious_pairs["gene_j"].astype(str)))

    rows = []
    for cid, row in tab.iterrows():
        present_genes = set(row.index[row.to_numpy(dtype=bool)].tolist())
        n_genes_present = len(present_genes)

        if n_genes_present < 2:
            rows.append({
                cell_col: cid,
                "hybrid_score": 0.0,
                "n_genes_present": n_genes_present,
                "n_present_suspicious_pairs": 0,
                "expected_suspicious_pairs": 0.0,
            })
            continue

        observed = 0
        expected = 0.0
        for gi, gj in pair_list:
            if gi in present_genes and gj in present_genes:
                observed += 1
                expected += p_pair.get((gi, gj), 0.0)

        denom = max(expected, expected_floor)
        score = float(observed) / denom if (observed > 0 or expected > 0) else 0.0
        rows.append({
            cell_col: cid,
            "hybrid_score": score,
            "n_genes_present": n_genes_present,
            "n_present_suspicious_pairs": int(observed),
            "expected_suspicious_pairs": float(expected),
        })

    return pd.DataFrame(rows)


def gene_program_entropy_per_cell(
    cell_gene_df: pd.DataFrame,
    program_map: Dict[str, str],
    *,
    cell_col: str = "global_cell_id",
) -> pd.DataFrame:
    if len(cell_gene_df) == 0:
        return pd.DataFrame(columns=[cell_col, "program_entropy", "program_entropy_norm", "n_active_programs"])

    df = cell_gene_df.copy()
    df["program"] = df["gene"].map(program_map).fillna(df["gene"])

    pg = (
        df.groupby([cell_col, "program"], sort=False)["count"]
        .sum()
        .reset_index()
    )

    rows = []
    for cid, g in pg.groupby(cell_col, sort=False):
        c = g["count"].to_numpy(dtype=np.float64)
        p = c / max(c.sum(), 1.0)
        ent = float(-(p * np.log2(np.clip(p, 1e-12, None))).sum())
        n_active = int((c > 0).sum())
        max_ent = math.log2(n_active) if n_active >= 2 else 0.0
        ent_norm = ent / max_ent if max_ent > 0 else 0.0
        rows.append({
            cell_col: cid,
            "program_entropy": ent,
            "program_entropy_norm": float(ent_norm),
            "n_active_programs": n_active,
        })

    return pd.DataFrame(rows)


def boundary_leakage_score(
    assign_df: pd.DataFrame,
    suspicious_pairs: pd.DataFrame,
    p_gene: Dict[str, float],
    *,
    cell_col: str = "global_cell_id",
    k: int = 8,
    max_transcripts: int = 2_000_000,
    seed: int = 0,
    expected_floor: float = 1e-3,
) -> pd.DataFrame:
    out_cols = [cell_col, "boundary_leakage", "n_tx_scored"]

    if len(assign_df) == 0 or len(suspicious_pairs) == 0:
        return pd.DataFrame(columns=out_cols)

    df = assign_df[[cell_col, "x", "y", "z", "gene"]].copy()

    n_full = len(df)
    if len(df) > int(max_transcripts):
        rng = np.random.default_rng(seed)
        keep_idx = rng.choice(len(df), size=int(max_transcripts), replace=False)
        df = df.iloc[np.sort(keep_idx)].copy()
        print(f"[BOUNDARY] subsampled transcripts: {len(df)} / {n_full}", flush=True)

    if len(df) <= 1:
        return pd.DataFrame(columns=out_cols)

    pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    cells = df[cell_col].to_numpy(dtype=np.int64)
    genes = df["gene"].astype(str).to_numpy()

    partner_map: Dict[str, set[str]] = {}
    for _, r in suspicious_pairs.iterrows():
        gi = str(r["gene_i"])
        gj = str(r["gene_j"])
        partner_map.setdefault(gi, set()).add(gj)
        partner_map.setdefault(gj, set()).add(gi)

    kk = int(min(k + 1, len(df)))
    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=kk)

    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    nn_idx = nn_idx[:, 1:]

    scores = np.full(len(df), np.nan, dtype=np.float32)

    for i in range(len(df)):
        gi = genes[i]
        partners = partner_map.get(gi)
        if not partners:
            continue

        nbr = nn_idx[i]
        if len(nbr) == 0:
            continue

        nbr = nbr[cells[nbr] != cells[i]]
        if len(nbr) == 0:
            continue

        nbr_genes = genes[nbr]
        obs = float(np.mean([g in partners for g in nbr_genes]))
        exp = float(np.mean([p_gene.get(g, 0.0) for g in partners])) if len(partners) else 0.0
        denom = max(exp, expected_floor)
        scores[i] = obs / denom

    tmp = pd.DataFrame({
        cell_col: cells,
        "boundary_leakage_tx": scores,
    }).dropna()

    if len(tmp) == 0:
        return pd.DataFrame(columns=out_cols)

    out = (
        tmp.groupby(cell_col, sort=False)
        .agg(boundary_leakage=("boundary_leakage_tx", "mean"),
             n_tx_scored=("boundary_leakage_tx", "size"))
        .reset_index()
    )
    return out


def spatial_transcript_purity_score(
    assign_df: pd.DataFrame,
    *,
    cell_col: str = "global_cell_id",
    k: int = 8,
    max_transcripts: int = 2_000_000,
    seed: int = 0,
    expected_floor: float = 0.05,
) -> pd.DataFrame:
    """
    Normalized spatial purity.

    For each transcript:
    - observed = fraction of k nearest neighbors from same cell
    - expected = global probability that a random transcript belongs to that same cell
    - normalized = observed / expected

    Higher is better.
    Around 1 = no better than chance given that cell's transcript abundance.
    >1 = more spatially coherent than expected.
    """
    if len(assign_df) == 0:
        return pd.DataFrame(columns=[cell_col, "spatial_purity", "n_tx_scored"])

    df = assign_df[[cell_col, "x", "y", "z"]].copy()

    n_full = len(df)
    if len(df) > int(max_transcripts):
        rng = np.random.default_rng(seed)
        keep_idx = rng.choice(len(df), size=int(max_transcripts), replace=False)
        df = df.iloc[np.sort(keep_idx)].copy()
        print(f"[PURITY] subsampled transcripts: {len(df)} / {n_full}", flush=True)

    if len(df) <= 1:
        return pd.DataFrame(columns=[cell_col, "spatial_purity", "n_tx_scored"])

    pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    cells = df[cell_col].to_numpy(dtype=np.int64)

    # expected same-cell probability from global transcript abundance
    cell_prob = pd.Series(cells).value_counts(normalize=True).to_dict()

    kk = int(min(k + 1, len(df)))
    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=kk)

    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    nn_idx = nn_idx[:, 1:]

    nbr_cells = cells[nn_idx]
    obs = (nbr_cells == cells[:, None]).mean(axis=1).astype(np.float32)
    exp = np.array([cell_prob.get(int(c), 0.0) for c in cells], dtype=np.float32)
    norm = obs / np.maximum(exp, expected_floor)

    tmp = pd.DataFrame({
        cell_col: cells,
        "spatial_purity_tx": norm,
    })

    out = (
        tmp.groupby(cell_col, sort=False)
        .agg(spatial_purity=("spatial_purity_tx", "mean"),
             n_tx_scored=("spatial_purity_tx", "size"))
        .reset_index()
    )
    return out


# ------------------------------------------------------------
# Plot helpers
# ------------------------------------------------------------
def _clip_for_plot(values: np.ndarray, pct: float) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return vals
    hi = float(np.quantile(vals, pct))
    return np.clip(vals, None, hi)


def _prep_violin_data(data: List[np.ndarray], clip_pct: float | None = None) -> Tuple[List[np.ndarray], float | None]:
    out = []
    ymax = None
    clipped_all = []

    for arr in data:
        arr = np.asarray(arr, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if clip_pct is not None and len(arr) > 0:
            arr = _clip_for_plot(arr, clip_pct)
            clipped_all.append(arr)
        out.append(arr if len(arr) > 0 else np.array([np.nan]))

    if clip_pct is not None and len(clipped_all) > 0:
        nonempty = [a for a in clipped_all if len(a) > 0]
        if len(nonempty) > 0:
            ymax = max(float(np.max(a)) for a in nonempty)
    return out, ymax


# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def make_pdf_figure(
    summary_df: pd.DataFrame,
    suspicious_dist: Dict[str, np.ndarray],
    hybrid_scores: Dict[str, pd.DataFrame],
    boundary_scores: Dict[str, pd.DataFrame],
    entropy_scores: Dict[str, pd.DataFrame],
    purity_scores: Dict[str, pd.DataFrame],
    out_pdf: str,
    ratio_plot_clip_pct: float = 0.99,
) -> None:
    methods = summary_df["method"].tolist()

    fig, axes = plt.subplots(4, 3, figsize=(16, 17))

    # a) suspicious coexpression
    ax = axes[0, 0]
    data = [suspicious_dist.get(m, np.array([], dtype=np.float64)) for m in methods]
    plot_data, ymax = _prep_violin_data(data, clip_pct=ratio_plot_clip_pct)
    vp = ax.violinplot(plot_data, showmeans=False, showmedians=True, showextrema=False)
    for body in vp["bodies"]:
        body.set_alpha(0.7)
    if ymax is not None and np.isfinite(ymax):
        ax.set_ylim(bottom=0, top=ymax * 1.05 if ymax > 0 else 1.0)
    ax.set_title("Suspicious coexpression")
    ax.set_ylabel("observed / expected\n(lower better)")
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=25, ha="right")

    # b) assigned transcripts
    ax = axes[0, 1]
    ax.bar(methods, summary_df["assigned_pct"].to_numpy())
    ax.set_title("Assigned transcripts")
    ax.set_ylabel("% of raw transcripts")
    ax.tick_params(axis="x", rotation=25)

    # c) segmented cells
    ax = axes[0, 2]
    ax.bar(methods, summary_df["n_cells"].to_numpy())
    if "expected_cell_count" in summary_df.columns:
        ax.axhline(float(summary_df["expected_cell_count"].iloc[0]), linestyle="--", linewidth=1)
    ax.set_title("Segmented cells")
    ax.set_ylabel("Cells")
    ax.tick_params(axis="x", rotation=25)

    # d) median tx/cell
    ax = axes[1, 0]
    ax.bar(methods, summary_df["median_tx_per_cell"].to_numpy())
    ax.set_title("Median transcripts / cell")
    ax.set_ylabel("Transcripts")
    ax.tick_params(axis="x", rotation=25)

    # e) median genes/cell
    ax = axes[1, 1]
    ax.bar(methods, summary_df["median_genes_per_cell"].to_numpy())
    ax.set_title("Median genes / cell")
    ax.set_ylabel("Genes")
    ax.tick_params(axis="x", rotation=25)

    # f) hybrid score fixed
    ax = axes[1, 2]
    data = [hybrid_scores.get(m, pd.DataFrame()).get("hybrid_score", pd.Series(dtype=float)).dropna().to_numpy()
            if len(hybrid_scores.get(m, pd.DataFrame())) else np.array([], dtype=np.float64)
            for m in methods]
    plot_data, ymax = _prep_violin_data(data, clip_pct=ratio_plot_clip_pct)
    vp = ax.violinplot(plot_data, showmeans=False, showmedians=True, showextrema=False)
    for body in vp["bodies"]:
        body.set_alpha(0.7)
    if ymax is not None and np.isfinite(ymax):
        ax.set_ylim(bottom=0, top=ymax * 1.05 if ymax > 0 else 1.0)
    ax.set_title("Hybrid-cell score (fixed)")
    ax.set_ylabel("observed / expected\nsuspicious pairs\n(lower better)")
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=25, ha="right")

    # g) boundary leakage fixed
    ax = axes[2, 0]
    data = [boundary_scores.get(m, pd.DataFrame()).get("boundary_leakage", pd.Series(dtype=float)).dropna().to_numpy()
            if len(boundary_scores.get(m, pd.DataFrame())) else np.array([], dtype=np.float64)
            for m in methods]
    plot_data, ymax = _prep_violin_data(data, clip_pct=ratio_plot_clip_pct)
    vp = ax.violinplot(plot_data, showmeans=False, showmedians=True, showextrema=False)
    for body in vp["bodies"]:
        body.set_alpha(0.7)
    if ymax is not None and np.isfinite(ymax):
        ax.set_ylim(bottom=0, top=ymax * 1.05 if ymax > 0 else 1.0)
    ax.set_title("Boundary leakage (fixed)")
    ax.set_ylabel("observed / expected\ncross-boundary suspicious signal\n(lower better)")
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=25, ha="right")

    # h) normalized program entropy
    ax = axes[2, 1]
    data = [entropy_scores.get(m, pd.DataFrame()).get("program_entropy_norm", pd.Series(dtype=float)).dropna().to_numpy()
            if len(entropy_scores.get(m, pd.DataFrame())) else np.array([], dtype=np.float64)
            for m in methods]
    plot_data, _ = _prep_violin_data(data, clip_pct=None)
    vp = ax.violinplot(plot_data, showmeans=False, showmedians=True, showextrema=False)
    for body in vp["bodies"]:
        body.set_alpha(0.7)
    ax.set_ylim(0, 1.02)
    ax.set_title("Gene-program entropy (normalized)")
    ax.set_ylabel("0 = pure, 1 = maximally mixed")
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=25, ha="right")

    # i) normalized spatial purity
    ax = axes[2, 2]
    data = [purity_scores.get(m, pd.DataFrame()).get("spatial_purity", pd.Series(dtype=float)).dropna().to_numpy()
            if len(purity_scores.get(m, pd.DataFrame())) else np.array([], dtype=np.float64)
            for m in methods]
    plot_data, ymax = _prep_violin_data(data, clip_pct=ratio_plot_clip_pct)
    vp = ax.violinplot(plot_data, showmeans=False, showmedians=True, showextrema=False)
    for body in vp["bodies"]:
        body.set_alpha(0.7)
    if ymax is not None and np.isfinite(ymax):
        ax.set_ylim(bottom=0, top=ymax * 1.05 if ymax > 0 else 1.0)
    ax.set_title("Spatial transcript purity (normalized)")
    ax.set_ylabel("observed / expected\nsame-cell neighbors\n(higher better)")
    ax.set_xticks(range(1, len(methods) + 1))
    ax.set_xticklabels(methods, rotation=25, ha="right")

    # j) predicted / expected cells
    ax = axes[3, 0]
    if "cell_count_ratio" in summary_df.columns:
        ax.bar(methods, summary_df["cell_count_ratio"].to_numpy())
        ax.axhline(1.0, linestyle="--", linewidth=1)
    ax.set_title("Predicted / expected cells")
    ax.set_ylabel("ideal = 1")
    ax.tick_params(axis="x", rotation=25)

    # k) median suspicious coexpression
    ax = axes[3, 1]
    if "median_suspicious_oe" in summary_df.columns:
        ax.bar(methods, summary_df["median_suspicious_oe"].to_numpy())
    ax.set_title("Median suspicious coexpression")
    ax.set_ylabel("lower better")
    ax.tick_params(axis="x", rotation=25)

    # l) median spatial purity
    ax = axes[3, 2]
    if "median_spatial_purity" in summary_df.columns:
        ax.bar(methods, summary_df["median_spatial_purity"].to_numpy())
    ax.set_title("Median spatial purity")
    ax.set_ylabel("higher better")
    ax.tick_params(axis="x", rotation=25)

    fig.suptitle("Segmentation quality benchmarking (normalized spatial purity)", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.975])

    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Benchmark segmentation quality with fixed hybrid, boundary leakage, and normalized spatial purity.")
    ap.add_argument("--raw_tx_path", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument(
        "--method",
        nargs=2,
        action="append",
        metavar=("NAME", "PARQUET"),
        required=True,
        help="Method name and parquet path. Can be repeated."
    )

    ap.add_argument("--key_decimals", type=int, default=3)
    ap.add_argument("--low_tx_threshold", type=int, default=10)

    ap.add_argument("--min_gene_prevalence", type=float, default=0.01)
    ap.add_argument("--max_gene_prevalence", type=float, default=0.40)
    ap.add_argument("--max_suspicious_pairs", type=int, default=5000)

    ap.add_argument("--tx_knn", type=int, default=8)
    ap.add_argument("--max_purity_transcripts", type=int, default=2_000_000)
    ap.add_argument("--max_boundary_transcripts", type=int, default=1_000_000)

    ap.add_argument("--expected_cell_count", type=float, default=None)
    ap.add_argument("--reference_method", type=str, default="OurMethod")

    ap.add_argument("--ratio_plot_clip_pct", type=float, default=0.99,
                    help="For ratio-based violin plots, clip at this percentile for display only.")
    ap.add_argument("--ratio_expected_floor", type=float, default=1e-3,
                    help="Minimum denominator for hybrid and boundary leakage ratios.")
    ap.add_argument("--purity_expected_floor", type=float, default=0.05,
                    help="Minimum denominator for normalized spatial purity.")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tx_raw = load_raw_transcripts(args.raw_tx_path, key_decimals=int(args.key_decimals))
    raw_n_tx = len(tx_raw)
    print(f"[RAW] transcripts: {raw_n_tx}")

    assign_dfs: Dict[str, pd.DataFrame] = {}
    cg_dfs: Dict[str, pd.DataFrame] = {}
    binary_mats: Dict[str, pd.DataFrame] = {}
    summaries = []

    for method_name, method_path in args.method:
        print(f"[LOAD] {method_name}")
        assign = load_assignments(method_path, key_decimals=int(args.key_decimals))
        cg = build_cell_gene_counts(assign)
        bm = build_binary_cell_gene_matrix(cg)

        assign_dfs[method_name] = assign
        cg_dfs[method_name] = cg
        binary_mats[method_name] = bm

        basic = basic_assignment_metrics(
            assign,
            raw_n_tx=raw_n_tx,
            low_tx_threshold=int(args.low_tx_threshold),
        )
        summaries.append({"method": method_name, **basic})

    summary_df = pd.DataFrame(summaries)

    if args.expected_cell_count is not None:
        expected_cell_count = float(args.expected_cell_count)
    else:
        ref = summary_df.loc[summary_df["method"] == args.reference_method]
        if len(ref) == 0:
            raise ValueError(f"reference_method '{args.reference_method}' not found")
        expected_cell_count = float(ref["n_cells"].iloc[0])

    summary_df["expected_cell_count"] = expected_cell_count
    summary_df["cell_count_ratio"] = summary_df["n_cells"] / max(expected_cell_count, 1e-8)
    summary_df["cell_count_error"] = np.abs(summary_df["n_cells"] - expected_cell_count) / max(expected_cell_count, 1e-8)

    suspicious_pairs = pooled_mutual_exclusivity_pairs(
        list(binary_mats.values()),
        min_prevalence=float(args.min_gene_prevalence),
        max_prevalence=float(args.max_gene_prevalence),
        max_pairs=int(args.max_suspicious_pairs),
    )
    suspicious_csv = os.path.join(args.out_dir, "suspicious_gene_pairs_pooled.csv")
    suspicious_pairs.to_csv(suspicious_csv, index=False)
    print(f"[SUSPICIOUS] pairs learned: {len(suspicious_pairs)}")
    print("Saved:", suspicious_csv)

    p_gene, p_pair = _pair_probability_maps(list(binary_mats.values()), suspicious_pairs)

    pooled_cols = sorted(set().union(*[set(m.columns) for m in binary_mats.values() if len(m)]))
    pooled_dummy = pd.DataFrame(columns=pooled_cols)
    program_map = compute_program_labels(pooled_dummy, suspicious_pairs)

    suspicious_dist: Dict[str, np.ndarray] = {}
    hybrid_scores: Dict[str, pd.DataFrame] = {}
    boundary_scores: Dict[str, pd.DataFrame] = {}
    entropy_scores: Dict[str, pd.DataFrame] = {}
    purity_scores: Dict[str, pd.DataFrame] = {}

    extra_rows = []
    method_seed_map = {name: i for i, (name, _) in enumerate(args.method)}

    for method_name, _ in args.method:
        dist = suspicious_pair_coexpression_distribution(binary_mats[method_name], suspicious_pairs)
        suspicious_dist[method_name] = dist

        hs = hybrid_cell_score_per_cell(
            cg_dfs[method_name],
            suspicious_pairs,
            p_pair,
            expected_floor=float(args.ratio_expected_floor),
        )
        hybrid_scores[method_name] = hs

        bs = boundary_leakage_score(
            assign_dfs[method_name],
            suspicious_pairs,
            p_gene,
            k=int(args.tx_knn),
            max_transcripts=int(args.max_boundary_transcripts),
            seed=method_seed_map[method_name],
            expected_floor=float(args.ratio_expected_floor),
        )
        boundary_scores[method_name] = bs

        es = gene_program_entropy_per_cell(cg_dfs[method_name], program_map)
        entropy_scores[method_name] = es

        ps = spatial_transcript_purity_score(
            assign_dfs[method_name],
            k=int(args.tx_knn),
            max_transcripts=int(args.max_purity_transcripts),
            seed=method_seed_map[method_name],
            expected_floor=float(args.purity_expected_floor),
        )
        purity_scores[method_name] = ps

        extra_rows.append({
            "method": method_name,
            "median_suspicious_oe": float(np.median(dist)) if len(dist) else np.nan,
            "mean_suspicious_oe": float(np.mean(dist)) if len(dist) else np.nan,
            "median_hybrid_score": float(hs["hybrid_score"].median()) if len(hs) else np.nan,
            "mean_hybrid_score": float(hs["hybrid_score"].mean()) if len(hs) else np.nan,
            "median_boundary_leakage": float(bs["boundary_leakage"].median()) if len(bs) else np.nan,
            "mean_boundary_leakage": float(bs["boundary_leakage"].mean()) if len(bs) else np.nan,
            "median_program_entropy": float(es["program_entropy"].median()) if len(es) else np.nan,
            "mean_program_entropy": float(es["program_entropy"].mean()) if len(es) else np.nan,
            "median_program_entropy_norm": float(es["program_entropy_norm"].median()) if len(es) else np.nan,
            "mean_program_entropy_norm": float(es["program_entropy_norm"].mean()) if len(es) else np.nan,
            "median_spatial_purity": float(ps["spatial_purity"].median()) if len(ps) else np.nan,
            "mean_spatial_purity": float(ps["spatial_purity"].mean()) if len(ps) else np.nan,
            "n_suspicious_pairs_used": int(len(dist)),
        })

        pd.DataFrame({"suspicious_oe_ratio": dist}).to_csv(
            os.path.join(args.out_dir, f"suspicious_oe_distribution_{method_name}.csv"),
            index=False,
        )
        hs.to_csv(os.path.join(args.out_dir, f"hybrid_scores_{method_name}.csv"), index=False)
        bs.to_csv(os.path.join(args.out_dir, f"boundary_leakage_{method_name}.csv"), index=False)
        es.to_csv(os.path.join(args.out_dir, f"program_entropy_{method_name}.csv"), index=False)
        ps.to_csv(os.path.join(args.out_dir, f"spatial_purity_{method_name}.csv"), index=False)

    extra_df = pd.DataFrame(extra_rows)
    summary_df = summary_df.merge(extra_df, on="method", how="left")

    summary_csv = os.path.join(args.out_dir, "segmentation_quality_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print("Saved:", summary_csv)

    out_pdf = os.path.join(args.out_dir, "segmentation_quality_benchmark.pdf")
    make_pdf_figure(
        summary_df,
        suspicious_dist,
        hybrid_scores,
        boundary_scores,
        entropy_scores,
        purity_scores,
        out_pdf,
        ratio_plot_clip_pct=float(args.ratio_plot_clip_pct),
    )
    print("Saved:", out_pdf)

    print("\n=== Summary ===")
    print(summary_df)


if __name__ == "__main__":
    main()
