#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy.spatial import cKDTree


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
    return (
        present.assign(v=1)
        .pivot_table(index=cell_col, columns="gene", values="v", fill_value=0, aggfunc="max")
        .astype(np.uint8)
    )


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


def _pair_probability_maps(binary_mats: List[pd.DataFrame], suspicious_pairs: pd.DataFrame):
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


def hybrid_cell_score_per_cell(
    cell_gene_df: pd.DataFrame,
    suspicious_pairs: pd.DataFrame,
    p_pair: Dict[Tuple[str, str], float],
    *,
    cell_col: str = "global_cell_id",
    expected_floor: float = 1e-3,
) -> pd.DataFrame:
    out_cols = [cell_col, "hybrid_score"]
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
        observed = 0
        expected = 0.0
        for gi, gj in pair_list:
            if gi in present_genes and gj in present_genes:
                observed += 1
                expected += p_pair.get((gi, gj), 0.0)
        score = float(observed) / max(expected, expected_floor) if (observed > 0 or expected > 0) else 0.0
        rows.append({cell_col: cid, "hybrid_score": score})
    return pd.DataFrame(rows)


def boundary_leakage_score(
    assign_df: pd.DataFrame,
    suspicious_pairs: pd.DataFrame,
    p_gene: Dict[str, float],
    *,
    cell_col: str = "global_cell_id",
    k: int = 8,
    max_transcripts: int = 1_000_000,
    seed: int = 0,
    expected_floor: float = 1e-3,
) -> pd.DataFrame:
    if len(assign_df) == 0 or len(suspicious_pairs) == 0:
        return pd.DataFrame(columns=[cell_col, "boundary_leakage"])

    df = assign_df[[cell_col, "x", "y", "z", "gene"]].copy()
    if len(df) > int(max_transcripts):
        rng = np.random.default_rng(seed)
        keep_idx = rng.choice(len(df), size=int(max_transcripts), replace=False)
        df = df.iloc[np.sort(keep_idx)].copy()

    pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    cells = df[cell_col].to_numpy(dtype=np.int64)
    genes = df["gene"].astype(str).to_numpy()

    partner_map: Dict[str, set[str]] = {}
    for _, r in suspicious_pairs.iterrows():
        gi = str(r["gene_i"]); gj = str(r["gene_j"])
        partner_map.setdefault(gi, set()).add(gj)
        partner_map.setdefault(gj, set()).add(gi)

    kk = int(min(k + 1, len(df)))
    if kk <= 1:
        return pd.DataFrame(columns=[cell_col, "boundary_leakage"])

    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=kk)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    nn_idx = nn_idx[:, 1:]

    scores = np.full(len(df), np.nan, dtype=np.float32)
    for i in range(len(df)):
        partners = partner_map.get(genes[i])
        if not partners:
            continue
        nbr = nn_idx[i]
        nbr = nbr[cells[nbr] != cells[i]]
        if len(nbr) == 0:
            continue
        nbr_genes = genes[nbr]
        obs = float(np.mean([g in partners for g in nbr_genes]))
        exp = float(np.mean([p_gene.get(g, 0.0) for g in partners])) if len(partners) else 0.0
        scores[i] = obs / max(exp, expected_floor)

    tmp = pd.DataFrame({cell_col: cells, "boundary_leakage_tx": scores}).dropna()
    if len(tmp) == 0:
        return pd.DataFrame(columns=[cell_col, "boundary_leakage"])

    return (
        tmp.groupby(cell_col, sort=False)
        .agg(boundary_leakage=("boundary_leakage_tx", "mean"))
        .reset_index()
    )


def spatial_transcript_purity_score(
    assign_df: pd.DataFrame,
    *,
    cell_col: str = "global_cell_id",
    k: int = 8,
    max_transcripts: int = 2_000_000,
    seed: int = 0,
    expected_floor: float = 0.05,
) -> pd.DataFrame:
    if len(assign_df) == 0:
        return pd.DataFrame(columns=[cell_col, "spatial_purity"])

    df = assign_df[[cell_col, "x", "y", "z"]].copy()
    if len(df) > int(max_transcripts):
        rng = np.random.default_rng(seed)
        keep_idx = rng.choice(len(df), size=int(max_transcripts), replace=False)
        df = df.iloc[np.sort(keep_idx)].copy()

    pts = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    cells = df[cell_col].to_numpy(dtype=np.int64)

    kk = int(min(k + 1, len(df)))
    if kk <= 1:
        return pd.DataFrame(columns=[cell_col, "spatial_purity"])

    cell_prob = pd.Series(cells).value_counts(normalize=True).to_dict()
    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=kk)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    nn_idx = nn_idx[:, 1:]

    nbr_cells = cells[nn_idx]
    obs = (nbr_cells == cells[:, None]).mean(axis=1).astype(np.float32)
    exp = np.array([cell_prob.get(int(c), 0.0) for c in cells], dtype=np.float32)
    norm = obs / np.maximum(exp, expected_floor)

    tmp = pd.DataFrame({cell_col: cells, "spatial_purity_tx": norm})
    return (
        tmp.groupby(cell_col, sort=False)
        .agg(spatial_purity=("spatial_purity_tx", "mean"))
        .reset_index()
    )


def parse_run_name(run_name: str) -> dict:
    out = {"run_name": run_name}
    for token in run_name.split("_"):
        if token.startswith("vx"):
            out["voxel_xy"] = float(token[2:])
        elif token.startswith("kr"):
            out["knn_r"] = float(token[2:])
        elif token.startswith("fg"):
            out["fg_thr"] = float(token[2:])
        elif token.startswith("ct"):
            out["center_thr"] = float(token[2:])
        elif token.startswith("sd"):
            out["seed_dist_xy"] = int(float(token[2:]))
    return out


def rank_summary(df: pd.DataFrame, cell_target: float | None) -> pd.DataFrame:
    out = df.copy()

    out["rank_suspicious"] = out["median_suspicious_oe"].rank(method="average", ascending=True)
    out["rank_boundary"] = out["median_boundary_leakage"].rank(method="average", ascending=True)
    out["rank_purity"] = out["median_spatial_purity"].rank(method="average", ascending=False)

    if cell_target is not None:
        out["cell_count_error_frac"] = (out["n_cells"] - float(cell_target)).abs() / max(float(cell_target), 1e-8)
        out["rank_cell_target"] = out["cell_count_error_frac"].rank(method="average", ascending=True)
        rank_cols = ["rank_suspicious", "rank_boundary", "rank_purity", "rank_cell_target"]
    else:
        out["rank_cells"] = out["n_cells"].rank(method="average", ascending=False)
        rank_cols = ["rank_suspicious", "rank_boundary", "rank_purity", "rank_cells"]

    out["composite_rank"] = out[rank_cols].mean(axis=1)
    return out.sort_values("composite_rank").reset_index(drop=True)


def make_overview_pdf(summary_df: pd.DataFrame, out_pdf: str, top_k: int = 20) -> None:
    df = summary_df.head(top_k).copy()
    labels = df["run_name"].tolist()

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    axes[0, 0].bar(labels, df["n_cells"])
    axes[0, 0].set_title("Cells")
    axes[0, 0].tick_params(axis="x", rotation=90)

    axes[0, 1].bar(labels, df["assigned_pct"])
    axes[0, 1].set_title("Assigned transcripts (%)")
    axes[0, 1].tick_params(axis="x", rotation=90)

    axes[0, 2].bar(labels, df["median_tx_per_cell"])
    axes[0, 2].set_title("Median transcripts / cell")
    axes[0, 2].tick_params(axis="x", rotation=90)

    axes[1, 0].bar(labels, df["median_suspicious_oe"])
    axes[1, 0].set_title("Median suspicious coexpression")
    axes[1, 0].set_ylabel("lower better")
    axes[1, 0].tick_params(axis="x", rotation=90)

    axes[1, 1].bar(labels, df["median_boundary_leakage"])
    axes[1, 1].set_title("Boundary leakage")
    axes[1, 1].set_ylabel("lower better")
    axes[1, 1].tick_params(axis="x", rotation=90)

    axes[1, 2].bar(labels, df["median_spatial_purity"])
    axes[1, 2].set_title("Spatial purity")
    axes[1, 2].set_ylabel("higher better")
    axes[1, 2].tick_params(axis="x", rotation=90)

    fig.suptitle(f"Top {len(df)} ablation runs", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, dpi=200)
    plt.close(fig)


def make_parameter_effects_pdf(summary_df: pd.DataFrame, out_pdf: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    specs = [
        ("voxel_xy", "median_spatial_purity", "Spatial purity vs voxel_xy", "higher better"),
        ("knn_r", "median_spatial_purity", "Spatial purity vs knn_r", "higher better"),
        ("fg_thr", "median_boundary_leakage", "Boundary leakage vs fg_thr", "lower better"),
        ("center_thr", "median_boundary_leakage", "Boundary leakage vs center_thr", "lower better"),
        ("seed_dist_xy", "n_cells", "Cell count vs seed_dist_xy", "cells"),
        ("seed_dist_xy", "median_suspicious_oe", "Suspicious coexpression vs seed_dist_xy", "lower better"),
    ]
    for ax, (xcol, ycol, title, ylab) in zip(axes.ravel(), specs):
        tmp = summary_df.groupby(xcol, as_index=False)[ycol].median().sort_values(xcol)
        ax.plot(tmp[xcol], tmp[ycol], marker="o")
        ax.set_title(title)
        ax.set_xlabel(xcol)
        ax.set_ylabel(ylab)

    fig.tight_layout()
    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, dpi=200)
    plt.close(fig)


def make_top_table_pdf(summary_df: pd.DataFrame, out_pdf: str, top_k: int = 15) -> None:
    rank = summary_df.head(top_k).copy()
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.axis("off")
    show_cols = [
        "run_name", "n_cells", "assigned_pct", "median_tx_per_cell",
        "median_suspicious_oe", "median_boundary_leakage",
        "median_spatial_purity", "composite_rank"
    ]
    arr = rank[show_cols].copy()
    for c in arr.columns:
        if c != "run_name":
            arr[c] = arr[c].astype(float).round(4)
    tbl = ax.table(cellText=arr.values, colLabels=show_cols, loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    ax.set_title(f"Top {min(top_k, len(rank))} runs", pad=20)
    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, dpi=200, bbox_inches="tight")
    plt.close(fig)


def find_assignment_path(run_dir: Path, preferred_name: str | None) -> Path | None:
    candidates: List[Path] = []
    if preferred_name:
        p = run_dir / preferred_name
        if p.exists():
            return p
    for name in [
        "transcript_assignments_global.filtered.parquet",
        "transcript_assignments_global.parquet",
    ]:
        p = run_dir / name
        if p.exists():
            return p
        candidates.extend(run_dir.glob(f"**/{name}"))
    return candidates[0] if candidates else None


def main():
    ap = argparse.ArgumentParser(description="Evaluate merged ablation outputs and summarize hyperparameter effects.")
    ap.add_argument("--raw_tx_path", required=True)
    ap.add_argument("--ablation_root", required=True, help="Folder with run subfolders, each containing merged global assignments.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--assignment_name", default="transcript_assignments_global.parquet",
                    help="Preferred parquet filename inside each run folder.")
    ap.add_argument("--key_decimals", type=int, default=3)
    ap.add_argument("--low_tx_threshold", type=int, default=10)
    ap.add_argument("--min_gene_prevalence", type=float, default=0.01)
    ap.add_argument("--max_gene_prevalence", type=float, default=0.40)
    ap.add_argument("--max_suspicious_pairs", type=int, default=5000)
    ap.add_argument("--tx_knn", type=int, default=8)
    ap.add_argument("--max_purity_transcripts", type=int, default=2_000_000)
    ap.add_argument("--max_boundary_transcripts", type=int, default=1_000_000)
    ap.add_argument("--limit_runs", type=int, default=0)
    ap.add_argument("--expected_cell_count", type=float, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tx_raw = load_raw_transcripts(args.raw_tx_path, key_decimals=int(args.key_decimals))
    raw_n_tx = len(tx_raw)
    print(f"[RAW] transcripts: {raw_n_tx}")

    ablation_root = Path(args.ablation_root)
    run_dirs = sorted([p for p in ablation_root.iterdir() if p.is_dir()])
    if args.limit_runs and args.limit_runs > 0:
        run_dirs = run_dirs[: int(args.limit_runs)]
    if not run_dirs:
        raise ValueError(f"No run folders found under {ablation_root}")

    assign_dfs: Dict[str, pd.DataFrame] = {}
    cg_dfs: Dict[str, pd.DataFrame] = {}
    binary_mats: Dict[str, pd.DataFrame] = {}
    rows: List[dict] = []

    for run_dir in run_dirs:
        run_name = run_dir.name
        assign_path = find_assignment_path(run_dir, args.assignment_name)
        if assign_path is None:
            print(f"[SKIP] {run_name}: no global assignment parquet found")
            continue
        print(f"[LOAD] {run_name} <- {assign_path}")
        assign = load_assignments(str(assign_path), key_decimals=int(args.key_decimals))
        cg = build_cell_gene_counts(assign)
        bm = build_binary_cell_gene_matrix(cg)

        assign_dfs[run_name] = assign
        cg_dfs[run_name] = cg
        binary_mats[run_name] = bm

        basic = basic_assignment_metrics(assign, raw_n_tx=raw_n_tx, low_tx_threshold=int(args.low_tx_threshold))
        rows.append({"run_name": run_name, **parse_run_name(run_name), **basic})

    if not rows:
        raise ValueError("No valid run folders with global assignments were found.")

    summary_df = pd.DataFrame(rows)

    suspicious_pairs = pooled_mutual_exclusivity_pairs(
        list(binary_mats.values()),
        min_prevalence=float(args.min_gene_prevalence),
        max_prevalence=float(args.max_gene_prevalence),
        max_pairs=int(args.max_suspicious_pairs),
    )
    suspicious_pairs.to_csv(out_dir / "suspicious_gene_pairs_pooled.csv", index=False)

    p_gene, p_pair = _pair_probability_maps(list(binary_mats.values()), suspicious_pairs)

    extra_rows = []
    for i, run_name in enumerate(summary_df["run_name"].tolist()):
        dist = suspicious_pair_coexpression_distribution(binary_mats[run_name], suspicious_pairs)
        hs = hybrid_cell_score_per_cell(cg_dfs[run_name], suspicious_pairs, p_pair)
        bs = boundary_leakage_score(
            assign_dfs[run_name], suspicious_pairs, p_gene,
            k=int(args.tx_knn), max_transcripts=int(args.max_boundary_transcripts), seed=i
        )
        ps = spatial_transcript_purity_score(
            assign_dfs[run_name],
            k=int(args.tx_knn), max_transcripts=int(args.max_purity_transcripts), seed=i
        )

        pd.DataFrame({"suspicious_oe_ratio": dist}).to_csv(out_dir / f"suspicious_oe_{run_name}.csv", index=False)
        hs.to_csv(out_dir / f"hybrid_{run_name}.csv", index=False)
        bs.to_csv(out_dir / f"boundary_{run_name}.csv", index=False)
        ps.to_csv(out_dir / f"purity_{run_name}.csv", index=False)

        extra_rows.append({
            "run_name": run_name,
            "median_suspicious_oe": float(np.median(dist)) if len(dist) else np.nan,
            "mean_suspicious_oe": float(np.mean(dist)) if len(dist) else np.nan,
            "median_hybrid_score": float(hs["hybrid_score"].median()) if len(hs) else np.nan,
            "mean_hybrid_score": float(hs["hybrid_score"].mean()) if len(hs) else np.nan,
            "median_boundary_leakage": float(bs["boundary_leakage"].median()) if len(bs) else np.nan,
            "mean_boundary_leakage": float(bs["boundary_leakage"].mean()) if len(bs) else np.nan,
            "median_spatial_purity": float(ps["spatial_purity"].median()) if len(ps) else np.nan,
            "mean_spatial_purity": float(ps["spatial_purity"].mean()) if len(ps) else np.nan,
            "n_suspicious_pairs_used": int(len(dist)),
        })

    summary_df = summary_df.merge(pd.DataFrame(extra_rows), on="run_name", how="left")
    summary_df = rank_summary(summary_df, cell_target=args.expected_cell_count)

    summary_df.to_csv(out_dir / "ablation_summary.csv", index=False)
    make_overview_pdf(summary_df, str(out_dir / "ablation_overview_top20.pdf"), top_k=20)
    make_parameter_effects_pdf(summary_df, str(out_dir / "ablation_parameter_effects.pdf"))
    make_top_table_pdf(summary_df, str(out_dir / "ablation_top_runs_table.pdf"), top_k=15)

    with open(out_dir / "evaluation_metadata.json", "w") as f:
        json.dump({
            "raw_tx_path": args.raw_tx_path,
            "ablation_root": args.ablation_root,
            "assignment_name": args.assignment_name,
            "n_runs_evaluated": int(len(summary_df)),
            "expected_cell_count": args.expected_cell_count,
            "note": "This evaluator expects merged global assignments per run "
                    "(e.g. transcript_assignments_global.parquet or .filtered.parquet)."
        }, f, indent=2)

    print("Saved:", out_dir / "ablation_summary.csv")
    print("Saved:", out_dir / "ablation_overview_top20.pdf")
    print("Saved:", out_dir / "ablation_parameter_effects.pdf")
    print("Saved:", out_dir / "ablation_top_runs_table.pdf")


if __name__ == "__main__":
    main()
