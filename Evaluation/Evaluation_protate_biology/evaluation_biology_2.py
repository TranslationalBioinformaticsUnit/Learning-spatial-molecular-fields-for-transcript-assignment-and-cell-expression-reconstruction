#!/usr/bin/env python3
"""
IMMUNE_EXCLUSION_DISCOVERY.py

Focused add-on analysis for prostate cancer TME immune exclusion.

Purpose
-------
Test whether our model uniquely recovers an immune-excluded tumor microenvironment
that Baysor/Proseg fail to recover.

This is not a generic benchmark. It specifically asks:

    Are immune cells depleted near inferred tumor regions relative to non-tumor regions,
    and is this supported by immune-regulatory ligand-receptor programs?

Inputs
------
Run this AFTER evaluation_biology.py.

Required files in --eval_dir:
    per_tool_tumor_regions.csv
    per_tool_ligand_receptor.csv  optional but recommended

Outputs
-------
    <out_prefix>_immune_exclusion_discovery.pdf
    <out_prefix>_immune_exclusion_scores.csv
    <out_prefix>_immune_distance_profiles.csv
    <out_prefix>_immune_lr_programs.csv
    <out_prefix>_selected_roi.csv

Main panels
-----------
1) Immune exclusion score with bootstrap CI and permutation p-value
2) Immune fraction as function of distance to tumor
3) Matched ROI maps highlighting tumor / immune / CAF cells
4) Immune checkpoint and chemokine LR enrichment
5) Summary table

Run
---
python IMMUNE_EXCLUSION_DISCOVERY.py \
  --eval_dir /path/to/prostate_p1 \
  --out_prefix prostate_p1_immune_exclusion \
  --near_dist 200 \
  --far_min_dist 500 \
  --far_max_dist 1200 \
  --n_boot 500 \
  --n_perm 500 \
  --roi_size 2500 \
  --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.neighbors import NearestNeighbors


TOOL_ORDER = ["our_model", "baysor", "proseg"]

IMMUNE_TYPES = ["T_cell", "B_cell", "Myeloid_Macrophage", "Plasma"]
CAF_TYPES = ["Fibroblast_CAF", "Smooth_Muscle_Pericyte"]
TUMOR_LIKE_TYPES = ["Tumor_Proliferative", "Tumor_EMT_Stress", "Luminal_Epithelial", "Basal_Epithelial"]

IMMUNE_EXCLUSION_LR = {
    "CD274-PDCD1",     # PD-L1 / PD-1 checkpoint
    "TGFB1-TGFBR1",
    "TGFB1-TGFBR2",
    "CXCL12-CXCR4",
    "CXCL12-ACKR3",
}
IMMUNE_TRAFFICKING_LR = {
    "CCL2-CCR2",
    "CCL5-CCR5",
    "CXCL9-CXCR3",
    "CXCL10-CXCR3",
    "MIF-CXCR4",
}
ALL_IMMUNE_LR = IMMUNE_EXCLUSION_LR | IMMUNE_TRAFFICKING_LR


def ordered_tools(values):
    vals = [str(v) for v in values]
    return [t for t in TOOL_ORDER if t in vals] + sorted([t for t in set(vals) if t not in TOOL_ORDER])


def load_tumor_regions(eval_dir: Path) -> pd.DataFrame:
    path = eval_dir / "per_tool_tumor_regions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    df = pd.read_csv(path)
    required = {"tool", "cell_id", "cx", "cy", "celltype", "tumor_region", "tumor_region_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")

    df = df.dropna(subset=["cx", "cy", "celltype"]).copy()
    df["tool"] = df["tool"].astype(str)
    df["celltype"] = df["celltype"].astype(str)
    df["tumor_region"] = df["tumor_region"].astype(bool)
    df["is_immune"] = df["celltype"].isin(IMMUNE_TYPES)
    df["is_caf"] = df["celltype"].isin(CAF_TYPES)
    df["is_tumor_like_type"] = df["celltype"].isin(TUMOR_LIKE_TYPES)
    return df


def load_lr(eval_dir: Path) -> pd.DataFrame:
    path = eval_dir / "per_tool_ligand_receptor.csv"
    if not path.exists():
        return pd.DataFrame()
    lr = pd.read_csv(path)
    if lr.empty:
        return lr
    lr["tool"] = lr["tool"].astype(str)
    lr["LR_pair"] = lr["LR_pair"].astype(str)
    if "source_celltype" in lr.columns:
        lr["source_celltype"] = lr["source_celltype"].astype(str)
    if "dominant_neighbor_celltype" in lr.columns:
        lr["dominant_neighbor_celltype"] = lr["dominant_neighbor_celltype"].astype(str)
    return lr


def add_distance_to_tumor(df_tool: pd.DataFrame) -> pd.DataFrame:
    """
    Distance from every cell to nearest tumor-region cell.
    Tumor-region cells have distance 0.
    """
    d = df_tool.dropna(subset=["cx", "cy"]).copy()
    tumor = d[d["tumor_region"]].copy()

    if tumor.shape[0] < 10:
        d["dist_to_tumor"] = np.nan
        return d

    tumor_xy = tumor[["cx", "cy"]].to_numpy(np.float32)
    all_xy = d[["cx", "cy"]].to_numpy(np.float32)

    nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree", n_jobs=-1)
    nn.fit(tumor_xy)
    dist, _ = nn.kneighbors(all_xy, return_distance=True)

    d["dist_to_tumor"] = dist[:, 0].astype(np.float32)
    return d


def bootstrap_ci_delta(near_values, far_values, n_boot=500, seed=0):
    """
    Delta = far immune fraction - near immune fraction.
    Positive = immune exclusion from tumor.
    """
    near_values = np.asarray(near_values, dtype=float)
    far_values = np.asarray(far_values, dtype=float)
    near_values = near_values[np.isfinite(near_values)]
    far_values = far_values[np.isfinite(far_values)]

    if near_values.size < 20 or far_values.size < 20:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    obs = float(np.mean(far_values) - np.mean(near_values))
    boots = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        n = rng.choice(near_values, size=near_values.size, replace=True)
        f = rng.choice(far_values, size=far_values.size, replace=True)
        boots[i] = np.mean(f) - np.mean(n)

    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def permutation_pvalue(near_values, far_values, n_perm=500, seed=0):
    """
    One-sided test for immune exclusion:
        H1: far immune fraction - near immune fraction > 0
    """
    near_values = np.asarray(near_values, dtype=float)
    far_values = np.asarray(far_values, dtype=float)
    near_values = near_values[np.isfinite(near_values)]
    far_values = far_values[np.isfinite(far_values)]

    if near_values.size < 20 or far_values.size < 20:
        return np.nan

    rng = np.random.default_rng(seed)
    obs = np.mean(far_values) - np.mean(near_values)
    pooled = np.concatenate([near_values, far_values])
    n_near = near_values.size

    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        near_p = perm[:n_near]
        far_p = perm[n_near:]
        stat = np.mean(far_p) - np.mean(near_p)
        if stat >= obs:
            count += 1

    return float((count + 1) / (n_perm + 1))


def compute_profiles_and_scores(
    df: pd.DataFrame,
    distance_bins: list[float],
    near_dist: float,
    far_min_dist: float,
    far_max_dist: float,
    n_boot: int,
    n_perm: int,
    seed: int,
):
    profile_rows = []
    score_rows = []
    annotated_all = []

    for ti, tool in enumerate(ordered_tools(df["tool"].unique())):
        d = df[df["tool"] == tool].copy()
        d = add_distance_to_tumor(d)
        d = d[np.isfinite(d["dist_to_tumor"])].copy()
        annotated_all.append(d)

        if d.empty:
            continue

        d["distance_bin"] = pd.cut(
            d["dist_to_tumor"],
            bins=distance_bins,
            include_lowest=True,
            right=False,
        )

        for b, sub in d.groupby("distance_bin", observed=True):
            if sub.shape[0] < 30:
                continue
            profile_rows.append({
                "tool": tool,
                "distance_bin": str(b),
                "distance_left": float(b.left),
                "distance_right": float(b.right),
                "distance_mid": float(0.5 * (b.left + b.right)),
                "n_cells": int(sub.shape[0]),
                "immune_fraction": float(sub["is_immune"].mean()),
                "caf_fraction": float(sub["is_caf"].mean()),
                "tumor_region_fraction": float(sub["tumor_region"].mean()),
                "mean_tumor_region_score": float(pd.to_numeric(sub["tumor_region_score"], errors="coerce").mean()),
            })

        near = d[d["dist_to_tumor"] < near_dist].copy()
        far = d[(d["dist_to_tumor"] >= far_min_dist) & (d["dist_to_tumor"] < far_max_dist)].copy()

        # If far window is empty, automatically fall back to the farthest 20% of non-tumor cells.
        fallback_used = False
        if far.shape[0] < 50:
            non_tumor = d[~d["tumor_region"]].copy()
            if non_tumor.shape[0] >= 100:
                q = np.nanquantile(non_tumor["dist_to_tumor"], 0.80)
                far = non_tumor[non_tumor["dist_to_tumor"] >= q].copy()
                fallback_used = True

        near_vals = near["is_immune"].astype(float).to_numpy()
        far_vals = far["is_immune"].astype(float).to_numpy()

        delta, lo, hi = bootstrap_ci_delta(near_vals, far_vals, n_boot=n_boot, seed=seed + ti)
        pval = permutation_pvalue(near_vals, far_vals, n_perm=n_perm, seed=seed + 101 + ti)

        near_immune = float(np.mean(near_vals)) if near_vals.size else np.nan
        far_immune = float(np.mean(far_vals)) if far_vals.size else np.nan
        near_caf = float(near["is_caf"].mean()) if near.shape[0] else np.nan
        far_caf = float(far["is_caf"].mean()) if far.shape[0] else np.nan

        score_rows.append({
            "tool": tool,
            "near_dist": near_dist,
            "far_min_dist": far_min_dist,
            "far_max_dist": far_max_dist,
            "fallback_far_window_used": bool(fallback_used),
            "near_immune_fraction": near_immune,
            "far_immune_fraction": far_immune,
            "immune_exclusion_score_far_minus_near": delta,
            "immune_exclusion_ci95_low": lo,
            "immune_exclusion_ci95_high": hi,
            "immune_exclusion_permutation_p_one_sided": pval,
            "near_caf_fraction": near_caf,
            "far_caf_fraction": far_caf,
            "caf_near_minus_far": near_caf - far_caf if np.isfinite(near_caf) and np.isfinite(far_caf) else np.nan,
            "n_near_cells": int(near.shape[0]),
            "n_far_cells": int(far.shape[0]),
            "max_dist_to_tumor": float(d["dist_to_tumor"].max()),
        })

    profile = pd.DataFrame(profile_rows)
    scores = pd.DataFrame(score_rows)
    annotated = pd.concat(annotated_all, ignore_index=True) if annotated_all else pd.DataFrame()

    return profile, scores, annotated


def compute_lr_programs(lr: pd.DataFrame) -> pd.DataFrame:
    if lr.empty:
        return pd.DataFrame()

    rows = []
    for tool in ordered_tools(lr["tool"].unique()):
        d = lr[lr["tool"] == tool].copy()

        def mean_for_pairs(pairs):
            sub = d[d["LR_pair"].isin(pairs)]
            if sub.empty:
                return np.nan
            return float(pd.to_numeric(sub["LR_enrichment_over_global"], errors="coerce").mean())

        rows.append({
            "tool": tool,
            "immune_exclusion_LR_mean": mean_for_pairs(IMMUNE_EXCLUSION_LR),
            "immune_trafficking_LR_mean": mean_for_pairs(IMMUNE_TRAFFICKING_LR),
            "all_immune_related_LR_mean": mean_for_pairs(ALL_IMMUNE_LR),
            "n_immune_exclusion_pairs": int(d[d["LR_pair"].isin(IMMUNE_EXCLUSION_LR)]["LR_pair"].nunique()),
            "n_immune_trafficking_pairs": int(d[d["LR_pair"].isin(IMMUNE_TRAFFICKING_LR)]["LR_pair"].nunique()),
        })

    return pd.DataFrame(rows)


def select_roi_max_immune_exclusion(annotated: pd.DataFrame, roi_size: float, grid_size: float) -> pd.DataFrame:
    """
    Select ROI using our_model where:
      tumor fraction is present,
      near-tumor immune is low,
      farther immune exists,
      CAF is present.
    """
    d = annotated[annotated["tool"] == "our_model"].copy()
    if d.empty:
        d = annotated.copy()

    d = d.dropna(subset=["cx", "cy", "dist_to_tumor"]).copy()
    d["gx"] = np.floor(d["cx"] / grid_size).astype(int)
    d["gy"] = np.floor(d["cy"] / grid_size).astype(int)

    rows = []
    for (gx, gy), sub in d.groupby(["gx", "gy"]):
        if sub.shape[0] < 300:
            continue

        tumor_frac = sub["tumor_region"].mean()
        immune_frac = sub["is_immune"].mean()
        caf_frac = sub["is_caf"].mean()

        near = sub[sub["dist_to_tumor"] < 200]
        far = sub[sub["dist_to_tumor"] >= np.nanquantile(sub["dist_to_tumor"], 0.75)]

        if near.shape[0] < 50 or far.shape[0] < 50:
            continue

        near_immune = near["is_immune"].mean()
        far_immune = far["is_immune"].mean()
        local_exclusion = far_immune - near_immune

        # prioritize a visible tumor + CAF/immune structure
        score = local_exclusion + 0.5 * caf_frac + 0.25 * tumor_frac

        rows.append({
            "gx": int(gx),
            "gy": int(gy),
            "x_center": float((gx + 0.5) * grid_size),
            "y_center": float((gy + 0.5) * grid_size),
            "roi_size": float(roi_size),
            "n_cells": int(sub.shape[0]),
            "tumor_fraction": float(tumor_frac),
            "immune_fraction": float(immune_frac),
            "caf_fraction": float(caf_frac),
            "near_immune_fraction": float(near_immune),
            "far_immune_fraction": float(far_immune),
            "local_immune_exclusion": float(local_exclusion),
            "roi_score": float(score),
        })

    roi = pd.DataFrame(rows)
    if roi.empty:
        return pd.DataFrame([{
            "x_center": float(d["cx"].median()),
            "y_center": float(d["cy"].median()),
            "roi_size": float(roi_size),
            "roi_score": np.nan,
        }])

    return roi.sort_values("roi_score", ascending=False).head(1).reset_index(drop=True)


def subset_roi(df: pd.DataFrame, roi: pd.Series) -> pd.DataFrame:
    half = float(roi["roi_size"]) / 2.0
    return df[
        (df["cx"] >= float(roi["x_center"]) - half)
        & (df["cx"] <= float(roi["x_center"]) + half)
        & (df["cy"] >= float(roi["y_center"]) - half)
        & (df["cy"] <= float(roi["y_center"]) + half)
    ].copy()


def downsample(df, n, seed):
    if df.shape[0] <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed)


def bar_with_ci(ax, scores, value, lo, hi, tools, title, ylabel):
    sp = scores.copy()
    sp["tool"] = pd.Categorical(sp["tool"], categories=tools, ordered=True)
    sp = sp.sort_values("tool")
    x = np.arange(sp.shape[0])
    y = pd.to_numeric(sp[value], errors="coerce").to_numpy(float)
    low = pd.to_numeric(sp[lo], errors="coerce").to_numpy(float)
    high = pd.to_numeric(sp[hi], errors="coerce").to_numpy(float)
    yerr = np.vstack([y - low, high - y])
    yerr = np.where(np.isfinite(yerr), yerr, 0)

    ax.bar(x, y, yerr=yerr, capsize=4)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, sp["tool"].astype(str), rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def plot_pdf(profile, scores, annotated, lr_prog, roi, out_pdf, max_points, seed):
    tools = ordered_tools(scores["tool"].unique())

    with PdfPages(out_pdf) as pdf:

        # Page 1: main immune-exclusion claim
        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 3)

        ax = fig.add_subplot(gs[0, 0])
        bar_with_ci(
            ax,
            scores,
            "immune_exclusion_score_far_minus_near",
            "immune_exclusion_ci95_low",
            "immune_exclusion_ci95_high",
            tools,
            "Immune exclusion score",
            "far immune - near immune",
        )

        # annotate p-values
        sp = scores.copy()
        sp["tool"] = pd.Categorical(sp["tool"], categories=tools, ordered=True)
        sp = sp.sort_values("tool")
        yvals = pd.to_numeric(sp["immune_exclusion_score_far_minus_near"], errors="coerce").to_numpy(float)
        for i, (_, row) in enumerate(sp.iterrows()):
            p = row.get("immune_exclusion_permutation_p_one_sided", np.nan)
            label = f"p={p:.3g}" if np.isfinite(p) else "p=NA"
            ax.text(i, yvals[i] + 0.002 if np.isfinite(yvals[i]) else 0.002, label, ha="center", va="bottom", fontsize=7)

        ax = fig.add_subplot(gs[0, 1])
        for tool in tools:
            d = profile[profile["tool"] == tool].sort_values("distance_mid")
            ax.plot(d["distance_mid"], d["immune_fraction"], marker="o", label=tool)
        ax.axvspan(0, scores["near_dist"].iloc[0], alpha=0.12)
        ax.set_xlabel("Distance to nearest tumor-region cell")
        ax.set_ylabel("Immune fraction")
        ax.set_title("Immune fraction vs tumor distance")
        ax.legend(frameon=False, fontsize=8)

        ax = fig.add_subplot(gs[0, 2])
        if lr_prog is not None and not lr_prog.empty:
            lp = lr_prog.copy()
            lp["tool"] = pd.Categorical(lp["tool"], categories=tools, ordered=True)
            lp = lp.sort_values("tool")
            x = np.arange(lp.shape[0])
            width = 0.35
            ax.bar(x - width/2, lp["immune_exclusion_LR_mean"], width, label="exclusion/checkpoint")
            ax.bar(x + width/2, lp["immune_trafficking_LR_mean"], width, label="trafficking")
            ax.set_xticks(x, lp["tool"].astype(str), rotation=20, ha="right")
            ax.set_ylabel("Mean LR enrichment")
            ax.set_title("Immune-regulatory LR programs")
            ax.legend(frameon=False, fontsize=8)
        else:
            ax.axis("off")

        ax = fig.add_subplot(gs[1, 0])
        sp = scores.copy()
        sp["tool"] = pd.Categorical(sp["tool"], categories=tools, ordered=True)
        sp = sp.sort_values("tool")
        ax.bar(sp["tool"].astype(str), sp["near_immune_fraction"], label="near tumor")
        ax.bar(sp["tool"].astype(str), sp["far_immune_fraction"], bottom=sp["near_immune_fraction"]*0, alpha=0.55, label="far/non-tumor")
        ax.set_ylabel("Immune fraction")
        ax.set_title("Near vs far immune abundance")
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(axis="x", rotation=20)

        ax = fig.add_subplot(gs[1, 1])
        ax.bar(sp["tool"].astype(str), sp["near_caf_fraction"], label="near tumor")
        ax.bar(sp["tool"].astype(str), sp["far_caf_fraction"], bottom=sp["near_caf_fraction"]*0, alpha=0.55, label="far/non-tumor")
        ax.set_ylabel("CAF fraction")
        ax.set_title("CAF abundance near tumor")
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(axis="x", rotation=20)

        ax = fig.add_subplot(gs[1, 2])
        cols = ["immune_exclusion_score_far_minus_near", "all_immune_related_LR_mean"]
        merged = scores[["tool", "immune_exclusion_score_far_minus_near"]].merge(
            lr_prog[["tool", "all_immune_related_LR_mean"]] if lr_prog is not None and not lr_prog.empty else pd.DataFrame(columns=["tool", "all_immune_related_LR_mean"]),
            on="tool",
            how="left",
        )
        merged["tool"] = pd.Categorical(merged["tool"], categories=tools, ordered=True)
        merged = merged.sort_values("tool")
        ax.scatter(
            merged["immune_exclusion_score_far_minus_near"],
            merged["all_immune_related_LR_mean"],
            s=80,
        )
        for _, row in merged.iterrows():
            ax.text(row["immune_exclusion_score_far_minus_near"], row["all_immune_related_LR_mean"], str(row["tool"]), fontsize=8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Immune exclusion score")
        ax.set_ylabel("Immune-related LR enrichment")
        ax.set_title("Spatial phenotype + mechanism")

        fig.suptitle("Candidate finding: immune-excluded tumor niche detected by our_model", y=1.02)
        fig.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: matched ROI maps
        roi_row = roi.iloc[0]
        fig, axs = plt.subplots(len(tools), 2, figsize=(10, 4 * len(tools)))
        if len(tools) == 1:
            axs = np.asarray([axs])

        color_code = {
            "Tumor region": 0,
            "Immune": 1,
            "CAF / smooth muscle": 2,
            "Other": 3,
        }

        for i, tool in enumerate(tools):
            d = annotated[annotated["tool"] == tool].copy()
            d = subset_roi(d, roi_row)
            d = downsample(d, max_points // max(1, len(tools)), seed)

            label = np.full(d.shape[0], "Other", dtype=object)
            label[d["is_caf"].to_numpy(bool)] = "CAF / smooth muscle"
            label[d["is_immune"].to_numpy(bool)] = "Immune"
            label[d["tumor_region"].to_numpy(bool)] = "Tumor region"

            c = np.array([color_code[x] for x in label])

            ax = axs[i, 0]
            sc = ax.scatter(d["cx"], d["cy"], c=c, s=2, alpha=0.75, linewidths=0, rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.invert_yaxis()
            ax.set_title(f"{tool}: tumor / immune / CAF ROI")
            ax.set_xlabel("x")
            ax.set_ylabel("y")

            ax = axs[i, 1]
            ax.scatter(d["cx"], d["cy"], c=d["dist_to_tumor"], s=2, alpha=0.75, linewidths=0, rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.invert_yaxis()
            ax.set_title(f"{tool}: distance to tumor")
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        handles = [
            plt.Line2D([0], [0], marker="o", linestyle="", markersize=6,
                       label=name, markerfacecolor=sc.cmap(sc.norm(idx)), markeredgecolor="none")
            for name, idx in color_code.items()
        ]
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
        fig.suptitle(
            f"Matched ROI selected from our_model: x={roi_row['x_center']:.0f}, y={roi_row['y_center']:.0f}, size={roi_row['roi_size']:.0f}",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: summary table
        tab = scores.copy()
        tab["tool"] = pd.Categorical(tab["tool"], categories=tools, ordered=True)
        tab = tab.sort_values("tool")
        show_cols = [
            "tool",
            "near_immune_fraction",
            "far_immune_fraction",
            "immune_exclusion_score_far_minus_near",
            "immune_exclusion_ci95_low",
            "immune_exclusion_ci95_high",
            "immune_exclusion_permutation_p_one_sided",
            "near_caf_fraction",
            "far_caf_fraction",
            "caf_near_minus_far",
            "fallback_far_window_used",
            "n_near_cells",
            "n_far_cells",
        ]
        show_cols = [c for c in show_cols if c in tab.columns]
        tab = tab[show_cols].copy()
        for c in tab.columns:
            if c != "tool" and tab[c].dtype != bool:
                tab[c] = pd.to_numeric(tab[c], errors="coerce").round(5)

        fig, ax = plt.subplots(figsize=(15, 3.5))
        ax.axis("off")
        table = ax.table(
            cellText=tab.drop(columns=["tool"]).values,
            rowLabels=tab["tool"].astype(str),
            colLabels=tab.columns[1:],
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.3)
        ax.set_title("Immune exclusion discovery score summary")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out_prefix", default="immune_exclusion_discovery")
    ap.add_argument("--near_dist", type=float, default=200.0)
    ap.add_argument("--far_min_dist", type=float, default=500.0)
    ap.add_argument("--far_max_dist", type=float, default=1200.0)
    ap.add_argument("--distance_bins", nargs="+", type=float,
                    default=[0, 50, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000])
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--n_perm", type=int, default=500)
    ap.add_argument("--roi_size", type=float, default=2500)
    ap.add_argument("--grid_size", type=float, default=500)
    ap.add_argument("--max_points", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)

    tumor = load_tumor_regions(eval_dir)
    lr = load_lr(eval_dir)

    profile, scores, annotated = compute_profiles_and_scores(
        tumor,
        distance_bins=args.distance_bins,
        near_dist=args.near_dist,
        far_min_dist=args.far_min_dist,
        far_max_dist=args.far_max_dist,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )

    lr_prog = compute_lr_programs(lr)
    roi = select_roi_max_immune_exclusion(annotated, roi_size=args.roi_size, grid_size=args.grid_size)

    out_pdf = eval_dir / f"{args.out_prefix}_immune_exclusion_discovery.pdf"
    out_scores = eval_dir / f"{args.out_prefix}_immune_exclusion_scores.csv"
    out_profile = eval_dir / f"{args.out_prefix}_immune_distance_profiles.csv"
    out_lr = eval_dir / f"{args.out_prefix}_immune_lr_programs.csv"
    out_roi = eval_dir / f"{args.out_prefix}_selected_roi.csv"

    scores.to_csv(out_scores, index=False)
    profile.to_csv(out_profile, index=False)
    lr_prog.to_csv(out_lr, index=False)
    roi.to_csv(out_roi, index=False)

    plot_pdf(profile, scores, annotated, lr_prog, roi, out_pdf, max_points=args.max_points, seed=args.seed)

    print(f"[DONE] Saved: {out_pdf}")
    print(f"[DONE] Saved: {out_scores}")
    print(f"[DONE] Saved: {out_profile}")
    print(f"[DONE] Saved: {out_lr}")
    print(f"[DONE] Saved: {out_roi}")


if __name__ == "__main__":
    main()
