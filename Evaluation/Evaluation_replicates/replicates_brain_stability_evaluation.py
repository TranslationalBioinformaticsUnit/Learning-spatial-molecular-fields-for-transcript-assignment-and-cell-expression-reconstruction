#!/usr/bin/env python3
from __future__ import annotations

import os
import glob
import math
import argparse
from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# CONFIG
# ============================================================

EXPECTED_CELLS = {
    "Rep1": 75000,
    "Rep2": 88000,
    "Rep3": 84000,
}

METHOD_ALIASES = {
    "A_model": "OurMethod",
    "OurMethod": "OurMethod",
    "B_baysor": "Baysor",
    "Baysor": "Baysor",
    "C_proseg": "Proseg",
    "Proseg": "Proseg",
}

DEFAULT_METHOD_ORDER = ["OurMethod", "Baysor", "Proseg"]

# +1 = higher is better, -1 = lower is better, None = special handling
METRIC_DIRECTION = {
    # ovrlpy-based
    "join_rate_pct": +1,
    "low_integrity_frac": -1,
    "median_mean_vsi": +1,
    "tx_weighted_mean_vsi": +1,
    "median_mean_vsi_large": +1,

    # no-reference benchmark
    "assigned_pct": +1,
    "cell_count_ratio": None,  # closer to 1 is better
    "median_tx_per_cell": +1,
    "median_genes_per_cell": +1,
    "low_tx_frac": -1,
    "median_suspicious_oe": -1,
    "median_hybrid_score": +1,   # as requested
    "median_boundary_leakage": -1,
    "median_program_entropy_norm": -1,
    "median_spatial_purity": +1,
}

CONTAMINATION_PRIORITY_METRICS = [
    "low_integrity_frac",
    "median_suspicious_oe",
]

CANDIDATE_METRICS = [
    "join_rate_pct",
    "low_integrity_frac",
    "median_mean_vsi",
    "tx_weighted_mean_vsi",
    "median_mean_vsi_large",
    "assigned_pct",
    "cell_count_ratio",
    "median_tx_per_cell",
    "median_genes_per_cell",
    "low_tx_frac",
    "median_suspicious_oe",
    "median_hybrid_score",
    "median_boundary_leakage",
    "median_program_entropy_norm",
    "median_spatial_purity",
]

# Exclude from the main brain metric plots only
BRAIN_METRIC_PLOT_EXCLUDE = {
    "join_rate_pct",
    "assigned_pct",
}


# ============================================================
# HELPERS
# ============================================================

def canonical_method(x: str) -> str:
    return METHOD_ALIASES.get(str(x), str(x))


def safe_read_csv(path: Optional[str]) -> Optional[pd.DataFrame]:
    if path is None or not os.path.exists(path):
        return None
    return pd.read_csv(path)


def extract_large_vsi_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if c.startswith("median_mean_vsi_nTx>="):
            return c
    return None


def compute_cv(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan
    mean_val = float(np.mean(vals))
    std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    if abs(mean_val) < 1e-12:
        return np.nan
    return std_val / abs(mean_val)


def zscore_series(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    mu = x.mean()
    sd = x.std(ddof=0)
    if pd.isna(sd) or sd < 1e-12:
        return pd.Series(np.zeros(len(x)), index=x.index, dtype=float)
    return (x - mu) / sd


def metric_goal_label(metric: str) -> str:
    if metric == "cell_count_ratio":
        return "closer to 1 is better"
    direction = METRIC_DIRECTION.get(metric, None)
    if direction == +1:
        return "higher is better"
    if direction == -1:
        return "lower is better"
    return ""


def minmax_scale_row(row: pd.Series) -> pd.Series:
    row = pd.to_numeric(row, errors="coerce")
    valid = row.dropna()
    if len(valid) == 0:
        return row * np.nan
    mn = valid.min()
    mx = valid.max()
    if abs(mx - mn) < 1e-12:
        return pd.Series(np.full(len(row), 0.5), index=row.index, dtype=float)
    return (row - mn) / (mx - mn)


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_ovrlpy_summary(df: pd.DataFrame, replicate: str) -> pd.DataFrame:
    df = df.copy()
    df["method"] = df["segmentation"].map(canonical_method)

    out = pd.DataFrame({
        "replicate": replicate,
        "method": df["method"],
        "low_integrity_frac": pd.to_numeric(df.get("low_integrity_frac"), errors="coerce"),
        "median_mean_vsi": pd.to_numeric(df.get("median_mean_vsi"), errors="coerce"),
        "tx_weighted_mean_vsi": pd.to_numeric(df.get("tx_weighted_mean_vsi"), errors="coerce"),
    })

    big_col = extract_large_vsi_col(df)
    if big_col is not None:
        out["median_mean_vsi_large"] = pd.to_numeric(df[big_col], errors="coerce")
    else:
        out["median_mean_vsi_large"] = np.nan

    return out


def normalize_join_rates(df: pd.DataFrame, replicate: str) -> pd.DataFrame:
    df = df.copy()
    df["method"] = df["segmentation"].map(canonical_method)

    return pd.DataFrame({
        "replicate": replicate,
        "method": df["method"],
        "join_rate_pct": pd.to_numeric(df.get("join_rate_pct"), errors="coerce"),
    })


def normalize_noref_summary(df: pd.DataFrame, replicate: str) -> pd.DataFrame:
    df = df.copy()
    df["method"] = df["method"].map(canonical_method)

    keep_cols = [
        "assigned_pct",
        "n_cells",
        "median_tx_per_cell",
        "median_genes_per_cell",
        "low_tx_frac",
        "median_suspicious_oe",
        "mean_suspicious_oe",
        "median_hybrid_score",
        "mean_hybrid_score",
        "median_boundary_leakage",
        "mean_boundary_leakage",
        "median_program_entropy_norm",
        "mean_program_entropy_norm",
        "median_spatial_purity",
        "mean_spatial_purity",
    ]

    out = pd.DataFrame({
        "replicate": replicate,
        "method": df["method"],
    })

    for c in keep_cols:
        out[c] = pd.to_numeric(df.get(c), errors="coerce") if c in df.columns else np.nan

    expected = EXPECTED_CELLS.get(replicate, np.nan)
    if "n_cells" in out.columns and np.isfinite(expected):
        out["cell_count_ratio"] = pd.to_numeric(out["n_cells"], errors="coerce") / float(expected)
    else:
        out["cell_count_ratio"] = np.nan

    return out


def merge_tables_by_keys(tables: List[Optional[pd.DataFrame]]) -> pd.DataFrame:
    valid = [t for t in tables if t is not None and len(t) > 0]
    if not valid:
        return pd.DataFrame(columns=["replicate", "method"])

    out = valid[0].copy()
    for t in valid[1:]:
        out = out.merge(t, on=["replicate", "method"], how="outer")
    return out


# ============================================================
# INPUT DISCOVERY
# ============================================================

def parse_replicate_spec(spec: str) -> Tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"Bad replicate spec: {spec}. Use Rep1=/path/to/dir")
    rep, path = spec.split("=", 1)
    return rep.strip(), path.strip()


def find_single_file(rep_dir: str, filename: str) -> Optional[str]:
    candidates = glob.glob(os.path.join(rep_dir, "**", filename), recursive=True)

    if len(candidates) == 0:
        return None
    if len(candidates) > 1:
        raise ValueError(
            f"Multiple files named {filename} found in {rep_dir}:\n" + "\n".join(candidates)
        )
    return candidates[0]


def load_one_replicate(rep_name: str, rep_dir: str) -> pd.DataFrame:
    ov_path = find_single_file(rep_dir, "segmentation_comparison_summary.csv")
    jr_path = find_single_file(rep_dir, "join_rates.csv")
    nr_path = find_single_file(rep_dir, "segmentation_quality_summary.csv")

    tables: List[Optional[pd.DataFrame]] = []

    ov = safe_read_csv(ov_path)
    if ov is not None:
        tables.append(normalize_ovrlpy_summary(ov, rep_name))

    jr = safe_read_csv(jr_path)
    if jr is not None:
        tables.append(normalize_join_rates(jr, rep_name))

    nr = safe_read_csv(nr_path)
    if nr is not None:
        tables.append(normalize_noref_summary(nr, rep_name))

    merged = merge_tables_by_keys(tables)
    if len(merged) == 0:
        raise FileNotFoundError(
            f"No recognized summary files found in {rep_dir}. "
            f"Expected segmentation_comparison_summary.csv and/or "
            f"segmentation_quality_summary.csv"
        )
    return merged


# ============================================================
# METRIC FILTERING
# ============================================================

def select_complete_metrics(
    df_long: pd.DataFrame,
    candidate_metrics: List[str],
    methods: List[str],
    replicates: List[str],
) -> Tuple[List[str], pd.DataFrame]:
    coverage_rows = []
    expected_pairs = {(r, m) for r in replicates for m in methods}

    for metric in candidate_metrics:
        if metric not in df_long.columns:
            coverage_rows.append({
                "metric": metric,
                "available_pairs": 0,
                "expected_pairs": len(expected_pairs),
                "complete": False,
            })
            continue

        tmp = df_long[["replicate", "method", metric]].copy()
        tmp[metric] = pd.to_numeric(tmp[metric], errors="coerce")

        nonmissing_pairs = set(
            tuple(x) for x in tmp.loc[tmp[metric].notna(), ["replicate", "method"]].to_numpy()
        )

        complete = (nonmissing_pairs == expected_pairs)
        coverage_rows.append({
            "metric": metric,
            "available_pairs": len(nonmissing_pairs),
            "expected_pairs": len(expected_pairs),
            "complete": complete,
        })

    coverage_df = pd.DataFrame(coverage_rows)
    selected = coverage_df.loc[coverage_df["complete"], "metric"].tolist()
    return selected, coverage_df


# ============================================================
# SUMMARIES
# ============================================================

def summarize_stability(df_long: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    rows = []

    for method, sub in df_long.groupby("method", sort=False, observed=False):
        for metric in metrics:
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue

            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

            rows.append({
                "method": method,
                "metric": metric,
                "n_replicates": int(len(vals)),
                "mean": mean_val,
                "std": std_val,
                "cv": compute_cv(vals),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "range": float(np.max(vals) - np.min(vals)),
            })

    return pd.DataFrame(rows)


def summarize_mean_values(df_long: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    rows = []

    for method, sub in df_long.groupby("method", sort=False, observed=False):
        for metric in metrics:
            vals = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue

            rows.append({
                "method": method,
                "metric": metric,
                "mean_value": float(np.mean(vals)),
                "std_value": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min_value": float(np.min(vals)),
                "max_value": float(np.max(vals)),
            })

    return pd.DataFrame(rows)


# ============================================================
# COMBINED RANKING: PERFORMANCE + STABILITY
# ============================================================

def _performance_value_for_metric(metric: str, values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")

    if metric == "cell_count_ratio":
        return -np.abs(np.log2(np.clip(values.astype(float), 1e-8, None)))

    direction = METRIC_DIRECTION.get(metric, None)
    if direction is None:
        return values * np.nan

    return direction * values.astype(float)


def compute_combined_method_ranking(
    mean_df: pd.DataFrame,
    stability_df: pd.DataFrame,
    metrics: List[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []

    method_order = [m for m in DEFAULT_METHOD_ORDER if m in mean_df["method"].astype(str).unique().tolist()]

    for metric in metrics:
        mean_sub = mean_df[mean_df["metric"] == metric].copy()
        stab_sub = stability_df[stability_df["metric"] == metric].copy()

        if len(mean_sub) == 0 or len(stab_sub) == 0:
            continue

        merged = mean_sub.merge(
            stab_sub[["method", "metric", "std"]],
            on=["method", "metric"],
            how="inner",
        )

        merged = merged.set_index("method").reindex(method_order).reset_index()
        if len(merged) < 2:
            continue

        # direction-corrected performance: higher always better
        merged["performance_value"] = _performance_value_for_metric(metric, merged["mean_value"])

        perf_mu = merged["performance_value"].mean()
        perf_sd = merged["performance_value"].std(ddof=0)
        if pd.isna(perf_sd) or perf_sd < 1e-12:
            merged["performance_z"] = 0.0
        else:
            merged["performance_z"] = (merged["performance_value"] - perf_mu) / perf_sd

        # lower SD = better stability
        stab_mu = merged["std"].mean()
        stab_sd = merged["std"].std(ddof=0)
        if pd.isna(stab_sd) or stab_sd < 1e-12:
            merged["stability_z"] = 0.0
        else:
            merged["stability_z"] = -(merged["std"] - stab_mu) / stab_sd

        merged["combined_metric_score"] = merged["performance_z"] + merged["stability_z"]

        rows.append(
            merged[[
                "method",
                "metric",
                "mean_value",
                "std",
                "performance_value",
                "performance_z",
                "stability_z",
                "combined_metric_score",
            ]]
        )

    if not rows:
        empty_metric = pd.DataFrame(columns=[
            "method", "metric", "mean_value", "std",
            "performance_value", "performance_z",
            "stability_z", "combined_metric_score"
        ])
        empty_rank = pd.DataFrame(columns=[
            "method",
            "mean_performance_z",
            "mean_stability_z",
            "combined_score",
            "n_metrics",
            "rank",
        ])
        return empty_metric, empty_rank

    metric_level_scores_df = pd.concat(rows, axis=0, ignore_index=True)

    method_ranking_df = (
        metric_level_scores_df.groupby("method", as_index=False, observed=False)
        .agg(
            mean_performance_z=("performance_z", "mean"),
            mean_stability_z=("stability_z", "mean"),
            combined_score=("combined_metric_score", "mean"),
            n_metrics=("metric", "nunique"),
        )
        .sort_values("combined_score", ascending=False)
        .reset_index(drop=True)
    )
    method_ranking_df["rank"] = np.arange(1, len(method_ranking_df) + 1)

    return metric_level_scores_df, method_ranking_df


# ============================================================
# QUALITY-ALIGNED SCORING
# ============================================================

def make_quality_aligned_long(df_long: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    rows = []

    for metric in metrics:
        tmp = df_long[["replicate", "method", metric]].copy()
        tmp["raw_value"] = pd.to_numeric(tmp[metric], errors="coerce")
        tmp = tmp.dropna(subset=["raw_value"]).copy()
        if len(tmp) == 0:
            continue

        if metric == "cell_count_ratio":
            tmp["quality_value"] = -np.abs(np.log2(np.clip(tmp["raw_value"].astype(float), 1e-8, None)))
        else:
            direction = METRIC_DIRECTION.get(metric, None)
            if direction is None:
                continue
            tmp["quality_value"] = direction * tmp["raw_value"].astype(float)

        tmp["quality_z"] = zscore_series(tmp["quality_value"])
        tmp["metric"] = metric
        rows.append(tmp[["replicate", "method", "metric", "raw_value", "quality_value", "quality_z"]])

    if not rows:
        return pd.DataFrame(columns=["replicate", "method", "metric", "raw_value", "quality_value", "quality_z"])

    return pd.concat(rows, axis=0, ignore_index=True)


def summarize_quality_scores(quality_long: pd.DataFrame) -> pd.DataFrame:
    if len(quality_long) == 0:
        return pd.DataFrame(columns=["replicate", "method", "mean_quality_score"])

    return (
        quality_long.groupby(["replicate", "method"], as_index=False, observed=False)
        .agg(
            mean_quality_score=("quality_z", "mean"),
            median_quality_score=("quality_z", "median"),
            n_metrics_used=("quality_z", "size"),
        )
    )


def compute_within_method_pairwise_corr(
    quality_long: pd.DataFrame,
    replicate_order: List[str],
    method_order: List[str],
) -> pd.DataFrame:
    rows = []

    for method in method_order:
        sub = quality_long[quality_long["method"] == method].copy()
        if len(sub) == 0:
            continue

        mat = sub.pivot_table(index="metric", columns="replicate", values="quality_z", aggfunc="mean")
        reps_present = [r for r in replicate_order if r in mat.columns]

        for r1, r2 in combinations(reps_present, 2):
            x = pd.to_numeric(mat[r1], errors="coerce")
            y = pd.to_numeric(mat[r2], errors="coerce")
            good = x.notna() & y.notna()

            if good.sum() < 2:
                corr = np.nan
            else:
                corr = float(np.corrcoef(x[good], y[good])[0, 1])

            rows.append({
                "method": method,
                "replicate_1": r1,
                "replicate_2": r2,
                "pair": f"{r1} vs {r2}",
                "pairwise_quality_corr": corr,
            })

    return pd.DataFrame(rows)


def summarize_pairwise_corr(pairwise_corr_df: pd.DataFrame) -> pd.DataFrame:
    if len(pairwise_corr_df) == 0:
        return pd.DataFrame(columns=["method", "mean_pairwise_quality_corr"])

    return (
        pairwise_corr_df.groupby("method", as_index=False, observed=False)
        .agg(
            mean_pairwise_quality_corr=("pairwise_quality_corr", "mean"),
            min_pairwise_quality_corr=("pairwise_quality_corr", "min"),
            max_pairwise_quality_corr=("pairwise_quality_corr", "max"),
        )
    )


# ============================================================
# PLOTTING
# ============================================================

def _plot_metric_group_scatter(
    fig,
    metrics: List[str],
    df_long: pd.DataFrame,
    methods: List[str],
    replicate_order: List[str],
    row_y_start: float,
    total_height: float,
):
    if len(metrics) == 0:
        return []

    ncols = 3
    nrows = math.ceil(len(metrics) / ncols)
    axes = []
    jitter_offsets = np.linspace(-0.12, 0.12, max(len(replicate_order), 1))

    left = 0.06
    right = 0.98
    width = right - left
    row_gap = 0.03
    col_gap = 0.03
    panel_w = (width - col_gap * (ncols - 1)) / ncols
    panel_h = (total_height - row_gap * (nrows - 1)) / nrows

    for idx, metric in enumerate(metrics):
        r = idx // ncols
        c = idx % ncols

        x0 = left + c * (panel_w + col_gap)
        y0 = row_y_start + (nrows - 1 - r) * (panel_h + row_gap)
        ax = fig.add_axes([x0, y0, panel_w, panel_h])
        axes.append(ax)

        sub = df_long[["replicate", "method", metric]].copy()
        sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
        x_positions = np.arange(len(methods))

        for xi, method in enumerate(methods):
            vals = sub[sub["method"] == method]
            y = vals[metric].dropna().to_numpy(dtype=float)

            for j, rep in enumerate(replicate_order):
                rep_vals = vals.loc[vals["replicate"] == rep, metric].dropna().to_numpy(dtype=float)
                if len(rep_vals):
                    ax.scatter(
                        np.full(len(rep_vals), xi + jitter_offsets[j]),
                        rep_vals,
                        s=45,
                        alpha=0.9,
                        label=rep if idx == 0 and xi == 0 else None,
                    )

            if len(y):
                m = float(np.mean(y))
                s = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
                ax.errorbar(
                    xi, m, yerr=s,
                    fmt="o",
                    markersize=8,
                    capsize=4,
                    elinewidth=2,
                    linewidth=2,
                )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=9)
        ax.set_title(f"{metric}\n{metric_goal_label(metric)}", fontsize=10)
        ax.grid(alpha=0.25, axis="y")

        if metric == "cell_count_ratio":
            ax.axhline(1.0, linestyle="--", linewidth=1)

    return axes


def plot_brain_metric_direction_split_scatter_pdf(
    df_long: pd.DataFrame,
    metrics_for_plot: List[str],
    out_pdf: str,
) -> None:
    methods = [m for m in DEFAULT_METHOD_ORDER if m in df_long["method"].astype(str).unique().tolist()]
    replicate_order = sorted(df_long["replicate"].dropna().unique().tolist())

    higher_metrics = [m for m in metrics_for_plot if METRIC_DIRECTION.get(m, None) == +1]
    lower_metrics = [m for m in metrics_for_plot if METRIC_DIRECTION.get(m, None) == -1]
    special_metrics = [m for m in metrics_for_plot if METRIC_DIRECTION.get(m, None) is None]

    def make_group(metrics: List[str], title: str):
        if len(metrics) == 0:
            return None

        ncols = 3
        nrows = math.ceil(len(metrics) / ncols)

        # taller figure so panels are less squashed
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(5.2 * ncols, 5.4 * nrows),
            squeeze=False
        )
        axes = axes.ravel()

        jitter_offsets = np.linspace(-0.12, 0.12, max(len(replicate_order), 1))

        for ax, metric in zip(axes, metrics):
            sub = df_long[["replicate", "method", metric]].copy()
            sub[metric] = pd.to_numeric(sub[metric], errors="coerce")

            x_positions = np.arange(len(methods))

            for xi, method in enumerate(methods):
                vals = sub[sub["method"] == method]
                y = vals[metric].dropna().to_numpy(dtype=float)

                for j, rep in enumerate(replicate_order):
                    rep_vals = vals.loc[vals["replicate"] == rep, metric].dropna().to_numpy(dtype=float)
                    if len(rep_vals):
                        ax.scatter(
                            np.full(len(rep_vals), xi + jitter_offsets[j]),
                            rep_vals,
                            s=55,
                            alpha=0.9,
                            label=rep if xi == 0 else None,
                        )

                if len(y):
                    m = float(np.mean(y))
                    s = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
                    ax.errorbar(
                        xi,
                        m,
                        yerr=s,
                        fmt="o",
                        markersize=9,
                        capsize=5,
                        elinewidth=2,
                    )

            ax.set_xticks(x_positions)
            ax.set_xticklabels(methods, rotation=20, ha="right")
            ax.set_title(f"{metric}\n{metric_goal_label(metric)}", fontsize=11)
            ax.grid(alpha=0.25, axis="y")

            if metric == "cell_count_ratio":
                ax.axhline(1.0, linestyle="--", linewidth=1)

        for k in range(len(metrics), len(axes)):
            fig.delaxes(axes[k])

        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            uniq = {}
            for h, l in zip(handles, labels):
                if l not in uniq:
                    uniq[l] = h
            fig.legend(
                list(uniq.values()),
                list(uniq.keys()),
                loc="upper center",
                ncol=max(1, len(uniq)),
                frameon=False,
            )

        fig.suptitle(title, fontsize=15)
        fig.tight_layout(rect=[0, 0, 1, 0.94])

        return fig

    with PdfPages(out_pdf) as pdf:
        if higher_metrics:
            fig = make_group(higher_metrics, "Higher is better (raw replicate values with mean ± SD)")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        if lower_metrics:
            fig = make_group(lower_metrics, "Lower is better (raw replicate values with mean ± SD)")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        if special_metrics:
            fig = make_group(special_metrics, "Closer to 1 is better (raw replicate values with mean ± SD)")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def _draw_heatmap(ax, pivot: pd.DataFrame, title: str, fmt: str = "{:.3f}", vmin=None, vmax=None):
    arr = pivot.to_numpy(dtype=float)
    im = ax.imshow(arr, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(title)

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt = "nan" if not np.isfinite(val) else fmt.format(val)
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)

    return im


def plot_stability_heatmap_pdf(stability_df: pd.DataFrame, metrics: List[str], out_pdf: str) -> None:
    """
    CV heatmap with per-metric min-max scaling across methods.
    The colors show relative stability within each metric, while annotations show original CV values.
    Lower CV = more stable.
    """
    if len(stability_df) == 0:
        return

    pivot = stability_df.pivot(index="metric", columns="method", values="cv")
    pivot = pivot.reindex(index=metrics, columns=[m for m in DEFAULT_METHOD_ORDER if m in pivot.columns])

    scaled = pivot.apply(minmax_scale_row, axis=1)

    fig, ax = plt.subplots(figsize=(1.8 * len(scaled.columns) + 3, 0.5 * len(scaled.index) + 3))
    im = ax.imshow(scaled.to_numpy(dtype=float), aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(scaled.columns)))
    ax.set_xticklabels(scaled.columns, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(scaled.index)))
    ax.set_yticklabels(scaled.index)
    ax.set_title("Stability (CV) across brain replicates\nmin-max scaled per metric (0=lowest CV, 1=highest CV)")

    for i in range(len(scaled.index)):
        for j in range(len(scaled.columns)):
            val = pivot.iloc[i, j]
            txt = "nan" if not np.isfinite(val) else f"{val:.3f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="relative CV within metric")
    fig.tight_layout()

    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_quality_consistency_pdf(
    quality_score_df: pd.DataFrame,
    pairwise_corr_df: pd.DataFrame,
    out_pdf: str,
) -> None:
    if len(quality_score_df) == 0:
        return

    replicate_order = sorted(quality_score_df["replicate"].dropna().unique().tolist())
    method_order = [m for m in DEFAULT_METHOD_ORDER if m in quality_score_df["method"].astype(str).unique().tolist()]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax1, ax2, ax3, ax4 = axes.ravel()

    qs_pivot = quality_score_df.pivot(index="replicate", columns="method", values="mean_quality_score")
    qs_pivot = qs_pivot.reindex(index=replicate_order, columns=method_order)
    im1 = _draw_heatmap(ax1, qs_pivot, "Quality-aligned score by replicate and method\nhigher = better overall", fmt="{:.2f}")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    if len(pairwise_corr_df):
        pair_order = sorted(pairwise_corr_df["pair"].unique().tolist())
        corr_pivot = pairwise_corr_df.pivot(index="pair", columns="method", values="pairwise_quality_corr")
        corr_pivot = corr_pivot.reindex(index=pair_order, columns=method_order)
        im2 = _draw_heatmap(
            ax2,
            corr_pivot,
            "Within-method replicate agreement\ncorrelation of quality-aligned metric profiles",
            fmt="{:.2f}",
            vmin=-1,
            vmax=1,
        )
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    else:
        ax2.axis("off")

    qsum = (
        quality_score_df.groupby("method", as_index=False, observed=False)
        .agg(
            mean_quality_score=("mean_quality_score", "mean"),
            sd_quality_score=("mean_quality_score", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
        )
    )
    qsum = qsum.set_index("method").reindex(method_order).reset_index()

    ax3.bar(qsum["method"], qsum["mean_quality_score"])
    ax3.errorbar(
        np.arange(len(qsum)),
        qsum["mean_quality_score"],
        yerr=qsum["sd_quality_score"],
        fmt="none",
        capsize=5,
        elinewidth=2,
    )
    ax3.axhline(0.0, linestyle="--", linewidth=1)
    ax3.set_title("Mean quality score across replicates")
    ax3.set_ylabel("higher = better")
    ax3.tick_params(axis="x", rotation=20)

    if len(pairwise_corr_df):
        psum = summarize_pairwise_corr(pairwise_corr_df)
        psum = psum.set_index("method").reindex(method_order).reset_index()

        ax4.bar(psum["method"], psum["mean_pairwise_quality_corr"])
        ax4.axhline(0.0, linestyle="--", linewidth=1)
        ax4.axhline(1.0, linestyle=":", linewidth=1)
        ax4.set_ylim(-1.05, 1.05)
        ax4.set_title("Mean within-method pairwise correlation")
        ax4.set_ylabel("higher = more consistent")
        ax4.tick_params(axis="x", rotation=20)
    else:
        ax4.axis("off")

    fig.suptitle("Quality-aware reproducibility summary", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_combined_ranking_pdf(
    method_ranking_df: pd.DataFrame,
    metric_level_scores_df: pd.DataFrame,
    out_pdf: str,
) -> None:
    if len(method_ranking_df) == 0:
        return

    method_order = method_ranking_df["method"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax1, ax2 = axes

    x = np.arange(len(method_ranking_df))
    w = 0.36

    ax1.bar(x - w/2, method_ranking_df["mean_performance_z"], width=w, label="performance")
    ax1.bar(x + w/2, method_ranking_df["mean_stability_z"], width=w, label="stability (from SD)")
    ax1.plot(x, method_ranking_df["combined_score"], marker="o", linewidth=2, label="combined")
    ax1.axhline(0.0, linestyle="--", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(method_ranking_df["method"], rotation=20, ha="right")
    ax1.set_title("Aggregate ranking components")
    ax1.set_ylabel("z-score")
    ax1.legend(frameon=False)

    pivot = metric_level_scores_df.pivot(index="metric", columns="method", values="combined_metric_score")
    pivot = pivot.reindex(columns=method_order)

    arr = pivot.to_numpy(dtype=float)
    im = ax2.imshow(arr, aspect="auto")

    ax2.set_xticks(np.arange(len(pivot.columns)))
    ax2.set_xticklabels(pivot.columns, rotation=20, ha="right")
    ax2.set_yticks(np.arange(len(pivot.index)))
    ax2.set_yticklabels(pivot.index)
    ax2.set_title("Combined score by metric\n(performance + SD-based stability)")

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt = "nan" if not np.isfinite(val) else f"{val:.2f}"
            ax2.text(j, i, txt, ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.suptitle("Performance + stability ranking", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_contamination_focus_pdf(
    df_long: pd.DataFrame,
    mean_df: pd.DataFrame,
    out_pdf: str,
) -> None:
    contamination_metrics = [
        m for m in CONTAMINATION_PRIORITY_METRICS
        if m in df_long.columns and m in mean_df["metric"].astype(str).tolist()
    ]

    if len(contamination_metrics) == 0:
        return

    methods = [m for m in DEFAULT_METHOD_ORDER if m in df_long["method"].astype(str).unique().tolist()]
    replicates = sorted(df_long["replicate"].dropna().unique().tolist())
    jitter_offsets = np.linspace(-0.10, 0.10, max(len(replicates), 1))

    fig, axes = plt.subplots(2, len(contamination_metrics), figsize=(6.5 * len(contamination_metrics), 8.8))
    if len(contamination_metrics) == 1:
        axes = np.array(axes).reshape(2, 1)

    for idx, metric in enumerate(contamination_metrics):
        ax = axes[0, idx]
        sub = df_long[["replicate", "method", metric]].copy()
        sub[metric] = pd.to_numeric(sub[metric], errors="coerce")

        x_positions = np.arange(len(methods))
        for xi, method in enumerate(methods):
            vals = sub[sub["method"] == method]
            y = vals[metric].dropna().to_numpy(dtype=float)

            for j, rep in enumerate(replicates):
                rep_vals = vals.loc[vals["replicate"] == rep, metric].dropna().to_numpy(dtype=float)
                if len(rep_vals):
                    ax.scatter(
                        np.full(len(rep_vals), xi + jitter_offsets[j]),
                        rep_vals,
                        s=65,
                        alpha=0.9,
                        label=rep if xi == 0 else None,
                    )

            if len(y):
                m = float(np.mean(y))
                s = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
                ax.errorbar(
                    xi, m, yerr=s,
                    fmt="o",
                    markersize=10,
                    capsize=5,
                    elinewidth=2,
                    linewidth=2,
                )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(methods, rotation=20, ha="right")
        ax.grid(alpha=0.25, axis="y")
        ax.set_title(f"{metric}\n{metric_goal_label(metric)}")

    for idx, metric in enumerate(contamination_metrics):
        ax = axes[1, idx]
        sub_mean = mean_df[mean_df["metric"] == metric].copy().set_index("method").reindex(methods).reset_index()

        x = np.arange(len(methods))
        w = 0.36

        ax.bar(x - w/2, sub_mean["mean_value"], width=w, label="mean raw value")
        ax.bar(x + w/2, sub_mean["std_value"], width=w, label="SD across replicates")

        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=20, ha="right")
        ax.set_title(f"{metric}\nmean raw value vs SD")
        ax.grid(alpha=0.25, axis="y")

    handles1, labels1 = axes[0, 0].get_legend_handles_labels()
    handles2, labels2 = axes[1, 0].get_legend_handles_labels()
    handles = handles1 + handles2
    labels = labels1 + labels2
    if handles:
        uniq = {}
        for h, l in zip(handles, labels):
            if l not in uniq:
                uniq[l] = h
        fig.legend(list(uniq.values()), list(uniq.keys()), loc="upper center", ncol=max(1, len(uniq)), frameon=False)

    fig.suptitle("Contamination-focused evaluation: raw performance and stability", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.92])

    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# REPORTING
# ============================================================

def contamination_ranking_table(mean_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    methods = [m for m in DEFAULT_METHOD_ORDER if m in mean_df["method"].astype(str).unique().tolist()]

    for metric in CONTAMINATION_PRIORITY_METRICS:
        sub = mean_df[mean_df["metric"] == metric].copy()
        if len(sub) == 0:
            continue

        sub = sub.set_index("method").reindex(methods).reset_index()

        for _, row in sub.iterrows():
            rows.append({
                "metric": metric,
                "method": row["method"],
                "mean_value": row["mean_value"],
                "std_value": row["std_value"],
            })

    return pd.DataFrame(rows)


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description="Analyze stability and contamination-focused reproducibility across brain replicates."
    )
    ap.add_argument(
        "--replicate",
        action="append",
        required=True,
        help="Replicate name and directory, e.g. Rep1=/path/to/brain1_out . Repeat for each replicate.",
    )
    ap.add_argument("--out_dir", required=True, help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    all_rep_tables = []
    for spec in args.replicate:
        rep_name, rep_dir = parse_replicate_spec(spec)
        if rep_name not in EXPECTED_CELLS:
            raise ValueError(
                f"Replicate {rep_name} missing from EXPECTED_CELLS config. "
                f"Known keys: {list(EXPECTED_CELLS.keys())}"
            )
        df_rep = load_one_replicate(rep_name, rep_dir)
        all_rep_tables.append(df_rep)

    df_long = pd.concat(all_rep_tables, axis=0, ignore_index=True)

    df_long["method"] = df_long["method"].astype(str)
    method_order_present = [m for m in DEFAULT_METHOD_ORDER if m in df_long["method"].unique().tolist()]
    replicate_order = sorted(df_long["replicate"].dropna().unique().tolist())

    df_long["method"] = pd.Categorical(df_long["method"], categories=method_order_present, ordered=True)
    df_long = df_long.sort_values(["method", "replicate"]).reset_index(drop=True)

    selected_metrics, coverage_df = select_complete_metrics(
        df_long=df_long,
        candidate_metrics=CANDIDATE_METRICS,
        methods=method_order_present,
        replicates=replicate_order,
    )

    if len(selected_metrics) == 0:
        raise ValueError("No metrics were complete across all replicates and methods.")

    contamination_metrics_included = [m for m in CONTAMINATION_PRIORITY_METRICS if m in selected_metrics]
    brain_metric_plot_metrics = [m for m in selected_metrics if m not in BRAIN_METRIC_PLOT_EXCLUDE]

    merged_csv = os.path.join(args.out_dir, "brain_replicates_merged_long.csv")
    coverage_csv = os.path.join(args.out_dir, "brain_metric_coverage.csv")
    df_long.to_csv(merged_csv, index=False)
    coverage_df.to_csv(coverage_csv, index=False)

    analysis_cols = ["replicate", "method"] + selected_metrics
    df_analysis = df_long[analysis_cols].copy()

    stability_df = summarize_stability(df_analysis, selected_metrics)
    stability_csv = os.path.join(args.out_dir, "brain_method_stability_summary.csv")
    stability_df.to_csv(stability_csv, index=False)

    mean_df = summarize_mean_values(df_analysis, selected_metrics)
    mean_csv = os.path.join(args.out_dir, "brain_method_mean_metric_summary.csv")
    mean_df.to_csv(mean_csv, index=False)

    metric_level_scores_df, method_ranking_df = compute_combined_method_ranking(
        mean_df=mean_df,
        stability_df=stability_df,
        metrics=selected_metrics,
    )
    metric_level_scores_csv = os.path.join(args.out_dir, "brain_metric_level_combined_scores.csv")
    method_ranking_csv = os.path.join(args.out_dir, "brain_method_combined_ranking.csv")
    metric_level_scores_df.to_csv(metric_level_scores_csv, index=False)
    method_ranking_df.to_csv(method_ranking_csv, index=False)

    quality_long = make_quality_aligned_long(df_analysis, selected_metrics)
    quality_long_csv = os.path.join(args.out_dir, "brain_quality_aligned_long.csv")
    quality_long.to_csv(quality_long_csv, index=False)

    quality_score_df = summarize_quality_scores(quality_long)
    quality_score_csv = os.path.join(args.out_dir, "brain_quality_score_by_replicate_method.csv")
    quality_score_df.to_csv(quality_score_csv, index=False)

    pairwise_corr_df = compute_within_method_pairwise_corr(
        quality_long=quality_long,
        replicate_order=replicate_order,
        method_order=method_order_present,
    )
    pairwise_corr_csv = os.path.join(args.out_dir, "brain_within_method_pairwise_quality_corr.csv")
    pairwise_corr_df.to_csv(pairwise_corr_csv, index=False)

    pairwise_corr_summary_df = summarize_pairwise_corr(pairwise_corr_df)
    pairwise_corr_summary_csv = os.path.join(args.out_dir, "brain_within_method_pairwise_quality_corr_summary.csv")
    pairwise_corr_summary_df.to_csv(pairwise_corr_summary_csv, index=False)

    contamination_summary_df = contamination_ranking_table(mean_df)
    contamination_summary_csv = os.path.join(args.out_dir, "brain_contamination_metric_summary.csv")
    contamination_summary_df.to_csv(contamination_summary_csv, index=False)

    brain_direction_scatter_pdf = os.path.join(args.out_dir, "brain_metric_direction_split_scatter.pdf")
    cv_heatmap_pdf = os.path.join(args.out_dir, "brain_metric_cv_heatmap.pdf")
    quality_pdf = os.path.join(args.out_dir, "brain_quality_consistency_summary.pdf")
    ranking_pdf = os.path.join(args.out_dir, "brain_method_combined_ranking.pdf")
    contamination_pdf = os.path.join(args.out_dir, "brain_contamination_focus_summary.pdf")

    plot_brain_metric_direction_split_scatter_pdf(df_analysis, brain_metric_plot_metrics, brain_direction_scatter_pdf)
    plot_stability_heatmap_pdf(stability_df, selected_metrics, cv_heatmap_pdf)
    plot_quality_consistency_pdf(quality_score_df, pairwise_corr_df, quality_pdf)
    plot_combined_ranking_pdf(method_ranking_df, metric_level_scores_df, ranking_pdf)
    plot_contamination_focus_pdf(df_analysis, mean_df, contamination_pdf)

    txt_path = os.path.join(args.out_dir, "brain_stability_report.txt")
    with open(txt_path, "w") as f:
        f.write("Brain replicate stability analysis\n")
        f.write("=" * 60 + "\n\n")

        f.write("Replicates included:\n")
        for spec in args.replicate:
            rep_name, rep_dir = parse_replicate_spec(spec)
            f.write(f"  - {rep_name}: {rep_dir} (expected_cells={EXPECTED_CELLS[rep_name]})\n")

        f.write("\nSelected metrics (complete for all methods and replicates):\n")
        for m in selected_metrics:
            tag = " [contamination-priority]" if m in CONTAMINATION_PRIORITY_METRICS else ""
            f.write(f"  - {m}{tag} ({metric_goal_label(m)})\n")

        f.write("\nMetrics used in brain direction-split scatter plots:\n")
        for m in brain_metric_plot_metrics:
            f.write(f"  - {m} ({metric_goal_label(m)})\n")

        f.write("\nMetrics excluded from brain direction-split scatter plots:\n")
        for m in sorted(BRAIN_METRIC_PLOT_EXCLUDE):
            if m in selected_metrics:
                f.write(f"  - {m}\n")

        f.write("\nContamination-priority metrics included:\n")
        if contamination_metrics_included:
            for m in contamination_metrics_included:
                f.write(f"  - {m}\n")
        else:
            f.write("  - None were complete across all methods and replicates.\n")

        higher_metrics = [m for m in brain_metric_plot_metrics if METRIC_DIRECTION.get(m, None) == +1]
        lower_metrics = [m for m in brain_metric_plot_metrics if METRIC_DIRECTION.get(m, None) == -1]
        special_metrics = [m for m in brain_metric_plot_metrics if METRIC_DIRECTION.get(m, None) is None]

        f.write("\nHigher-is-better metrics in brain plots:\n")
        for m in higher_metrics:
            f.write(f"  - {m}\n")

        f.write("\nLower-is-better metrics in brain plots:\n")
        for m in lower_metrics:
            f.write(f"  - {m}\n")

        f.write("\nCloser-to-1 metrics in brain plots:\n")
        for m in special_metrics:
            f.write(f"  - {m}\n")

        f.write("\nMetric coverage table:\n")
        f.write(coverage_df.to_string(index=False))
        f.write("\n")

        f.write("\nPer-method mean metric summary:\n")
        f.write(mean_df.to_string(index=False))
        f.write("\n")

        f.write("\nPer-method stability summary:\n")
        f.write(stability_df.to_string(index=False))
        f.write("\n")

        f.write("\nMetric-level combined scores:\n")
        f.write(metric_level_scores_df.to_string(index=False))
        f.write("\n")

        f.write("\nMethod combined ranking:\n")
        f.write(method_ranking_df.to_string(index=False))
        f.write("\n")

        f.write("\nQuality score by replicate and method:\n")
        f.write(quality_score_df.to_string(index=False))
        f.write("\n")

        f.write("\nWithin-method pairwise replicate agreement:\n")
        f.write(pairwise_corr_df.to_string(index=False))
        f.write("\n")

        f.write("\nContamination metric summary (mean + SD):\n")
        f.write(contamination_summary_df.to_string(index=False))
        f.write("\n")

    print("Saved:", merged_csv)
    print("Saved:", coverage_csv)
    print("Saved:", mean_csv)
    print("Saved:", stability_csv)
    print("Saved:", metric_level_scores_csv)
    print("Saved:", method_ranking_csv)
    print("Saved:", quality_long_csv)
    print("Saved:", quality_score_csv)
    print("Saved:", pairwise_corr_csv)
    print("Saved:", pairwise_corr_summary_csv)
    print("Saved:", contamination_summary_csv)
    print("Saved:", brain_direction_scatter_pdf)
    print("Saved:", cv_heatmap_pdf)
    print("Saved:", quality_pdf)
    print("Saved:", ranking_pdf)
    print("Saved:", contamination_pdf)
    print("Saved:", txt_path)

    print("\n=== Selected metrics ===")
    print(selected_metrics)

    print("\n=== Brain metric plot metrics ===")
    print(brain_metric_plot_metrics)

    print("\n=== Contamination-priority metrics included ===")
    print(contamination_metrics_included if contamination_metrics_included else "None")

    print("\n=== Method combined ranking ===")
    print(method_ranking_df if len(method_ranking_df) else "No ranking available.")


if __name__ == "__main__":
    main()