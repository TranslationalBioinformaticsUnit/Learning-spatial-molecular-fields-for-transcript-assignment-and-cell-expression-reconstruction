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
    "Colon-P1": 677000,
    "Lung-P1": 353000,
    "Prostate-P1": 721000,
    "Brain-R1": 75000,
    "Brain-R2": 88000,
    "Brain-R3": 84000,
    "kidney-P1-2D": 97560,
    "Stomach-P1-2D": 6351,
    # optional if you later add them:
    "Prostate-P2": 994000,
    "Liver-P1": 568000,
}

DATASET_ORDER = [
    "Colon-P1",
    "Lung-P1",
    "Prostate-P1",
    "Brain-R1",
    "Brain-R2",
    "Brain-R3",
    "Prostate-P2",
    "Liver-P1",
    "Stomach-P1-2D",
    "kidney-P1-2D"
]

METHOD_ALIASES = {
    "A_model": "OurMethod",
    "OurMethod": "OurMethod",
    "B_baysor": "Baysor",
    "Baysor": "Baysor",
    "C_proseg": "Proseg",
    "Proseg": "Proseg",
}

METHOD_ORDER = ["OurMethod", "Baysor", "Proseg"]

# +1 = higher better, -1 = lower better, None = special handling
METRIC_DIRECTION = {
    "join_rate_pct": +1,
    "low_integrity_frac": -1,
    "median_mean_vsi": +1,
    "tx_weighted_mean_vsi": +1,
    "median_mean_vsi_large": +1,
    "assigned_pct": +1,
    "cell_count_ratio": None,  # closer to 1 is better
    "median_tx_per_cell": +1,
    "median_genes_per_cell": +1,
    "low_tx_frac": -1,
    "median_suspicious_oe": -1,
    "median_hybrid_score": +1,   # per your preference
    "median_boundary_leakage": -1,
    "median_program_entropy_norm": -1,
    "median_spatial_purity": +1,
}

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

# Main benchmark emphasis
KEY_TABLE_METRICS = [
    "low_integrity_frac",
    "median_suspicious_oe",
    "median_mean_vsi",
    "tx_weighted_mean_vsi",
    "median_mean_vsi_large",
    "cell_count_ratio",
    "median_tx_per_cell",
    "median_genes_per_cell",
    "median_boundary_leakage",
    "median_program_entropy_norm",
    "median_spatial_purity",
    "median_hybrid_score",
]

# Metrics for the overall score
OVERALL_SCORE_METRICS = [
    "low_integrity_frac",
    "median_suspicious_oe",
    "median_mean_vsi",
    "tx_weighted_mean_vsi",
    "median_mean_vsi_large",
    "cell_count_ratio",
    "median_tx_per_cell",
    "median_genes_per_cell",
    "median_boundary_leakage",
    "median_program_entropy_norm",
    "median_spatial_purity",
    "median_hybrid_score",
]

# Metrics to show as main raw-value panels
KEY_PANEL_METRICS = [
    "low_integrity_frac",
    "median_suspicious_oe",
    "median_mean_vsi",
    "median_spatial_purity",
    "cell_count_ratio",
    "median_boundary_leakage",
    "median_program_entropy_norm",
    "median_tx_per_cell",
    "median_genes_per_cell",
]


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


def performance_value_for_metric(metric: str, values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")

    if metric == "cell_count_ratio":
        return -np.abs(np.log2(np.clip(values.astype(float), 1e-8, None)))

    direction = METRIC_DIRECTION.get(metric, None)
    if direction is None:
        return values * np.nan

    return direction * values.astype(float)


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_ovrlpy_summary(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    df = df.copy()
    df["method"] = df["segmentation"].map(canonical_method)

    out = pd.DataFrame({
        "dataset": dataset,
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


def normalize_join_rates(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    df = df.copy()
    df["method"] = df["segmentation"].map(canonical_method)

    return pd.DataFrame({
        "dataset": dataset,
        "method": df["method"],
        "join_rate_pct": pd.to_numeric(df.get("join_rate_pct"), errors="coerce"),
    })


def normalize_noref_summary(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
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
        "dataset": dataset,
        "method": df["method"],
    })

    for c in keep_cols:
        out[c] = pd.to_numeric(df.get(c), errors="coerce") if c in df.columns else np.nan

    expected = EXPECTED_CELLS.get(dataset, np.nan)
    if "n_cells" in out.columns and np.isfinite(expected):
        out["cell_count_ratio"] = pd.to_numeric(out["n_cells"], errors="coerce") / float(expected)
    else:
        out["cell_count_ratio"] = np.nan

    return out


def merge_tables_by_keys(tables: List[Optional[pd.DataFrame]]) -> pd.DataFrame:
    valid = [t for t in tables if t is not None and len(t) > 0]
    if not valid:
        return pd.DataFrame(columns=["dataset", "method"])

    out = valid[0].copy()
    for t in valid[1:]:
        out = out.merge(t, on=["dataset", "method"], how="outer")
    return out


# ============================================================
# INPUT DISCOVERY
# ============================================================

def parse_dataset_spec(spec: str) -> Tuple[str, str]:
    if "=" not in spec:
        raise ValueError(f"Bad dataset spec: {spec}. Use 'Dataset name=/path/to/dir'")
    name, path = spec.split("=", 1)
    return name.strip(), path.strip()


def find_single_file(dataset_dir: str, filename: str) -> Optional[str]:
    candidates = glob.glob(os.path.join(dataset_dir, "**", filename), recursive=True)
    if len(candidates) == 0:
        return None
    if len(candidates) > 1:
        raise ValueError(
            f"Multiple files named {filename} found in {dataset_dir}:\n" + "\n".join(candidates)
        )
    return candidates[0]


def load_one_dataset(dataset_name: str, dataset_dir: str) -> pd.DataFrame:
    ov_path = find_single_file(dataset_dir, "segmentation_comparison_summary.csv")
    jr_path = find_single_file(dataset_dir, "join_rates.csv")
    nr_path = find_single_file(dataset_dir, "segmentation_quality_summary.csv")

    tables: List[Optional[pd.DataFrame]] = []

    ov = safe_read_csv(ov_path)
    if ov is not None:
        tables.append(normalize_ovrlpy_summary(ov, dataset_name))

    jr = safe_read_csv(jr_path)
    if jr is not None:
        tables.append(normalize_join_rates(jr, dataset_name))

    nr = safe_read_csv(nr_path)
    if nr is not None:
        tables.append(normalize_noref_summary(nr, dataset_name))

    merged = merge_tables_by_keys(tables)
    if len(merged) == 0:
        raise FileNotFoundError(
            f"No recognized summary files found in {dataset_dir}. "
            f"Expected segmentation_comparison_summary.csv and/or segmentation_quality_summary.csv"
        )
    return merged


# ============================================================
# COVERAGE / SELECTION
# ============================================================

def select_complete_metrics(
    df_long: pd.DataFrame,
    candidate_metrics: List[str],
    datasets: List[str],
    methods: List[str],
) -> Tuple[List[str], pd.DataFrame]:
    coverage_rows = []
    expected_pairs = {(d, m) for d in datasets for m in methods}

    for metric in candidate_metrics:
        if metric not in df_long.columns:
            coverage_rows.append({
                "metric": metric,
                "available_pairs": 0,
                "expected_pairs": len(expected_pairs),
                "complete": False,
            })
            continue

        tmp = df_long[["dataset", "method", metric]].copy()
        tmp[metric] = pd.to_numeric(tmp[metric], errors="coerce")

        nonmissing_pairs = set(
            tuple(x) for x in tmp.loc[tmp[metric].notna(), ["dataset", "method"]].to_numpy()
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
# OVERALL SCORING
# ============================================================

def compute_dataset_method_scores(
    df_long: pd.DataFrame,
    metrics: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each dataset and metric:
      - direction-correct values so higher is always better
      - z-score across methods within dataset-metric
    Then average across metrics per dataset-method.
    """
    rows = []

    for dataset in df_long["dataset"].dropna().unique():
        subd = df_long[df_long["dataset"] == dataset].copy()

        for metric in metrics:
            tmp = subd[["dataset", "method", metric]].copy()
            tmp["raw_value"] = pd.to_numeric(tmp[metric], errors="coerce")
            tmp = tmp.dropna(subset=["raw_value"]).copy()

            if len(tmp) < 2:
                continue

            tmp["performance_value"] = performance_value_for_metric(metric, tmp["raw_value"])
            tmp["metric_score_z"] = zscore_series(tmp["performance_value"])
            tmp["metric"] = metric
            rows.append(tmp[["dataset", "method", "metric", "raw_value", "performance_value", "metric_score_z"]])

    metric_score_long = pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()

    if len(metric_score_long) == 0:
        return metric_score_long, pd.DataFrame(columns=["dataset", "method", "overall_score", "n_metrics_used", "rank_within_dataset"])

    dataset_method_score = (
        metric_score_long.groupby(["dataset", "method"], as_index=False, observed=False)
        .agg(
            overall_score=("metric_score_z", "mean"),
            n_metrics_used=("metric_score_z", "size"),
        )
    )

    dataset_method_score["rank_within_dataset"] = (
        dataset_method_score.groupby("dataset", observed=False)["overall_score"]
        .rank(ascending=False, method="dense")
    )

    return metric_score_long, dataset_method_score


def compute_method_summary(dataset_method_score: pd.DataFrame) -> pd.DataFrame:
    if len(dataset_method_score) == 0:
        return pd.DataFrame(columns=[
            "method", "mean_overall_score", "sd_overall_score", "wins", "mean_rank"
        ])

    wins = (
        dataset_method_score.loc[dataset_method_score["rank_within_dataset"] == 1]
        .groupby("method", observed=False)
        .size()
        .rename("wins")
    )

    out = (
        dataset_method_score.groupby("method", as_index=False, observed=False)
        .agg(
            mean_overall_score=("overall_score", "mean"),
            sd_overall_score=("overall_score", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
            mean_rank=("rank_within_dataset", "mean"),
        )
    )

    out = out.merge(wins, on="method", how="left")
    out["wins"] = out["wins"].fillna(0).astype(int)
    out = out.sort_values(["mean_overall_score", "wins"], ascending=[False, False]).reset_index(drop=True)
    return out


# ============================================================
# TABLE BUILDING
# ============================================================

def build_key_table(
    df_long: pd.DataFrame,
    dataset_method_score: pd.DataFrame,
    metrics: List[str],
) -> pd.DataFrame:
    keep = ["dataset", "method"] + [m for m in metrics if m in df_long.columns]
    out = df_long[keep].copy()

    out = out.merge(
        dataset_method_score[["dataset", "method", "overall_score", "rank_within_dataset"]],
        on=["dataset", "method"],
        how="left",
    )

    dataset_cat = [d for d in DATASET_ORDER if d in out["dataset"].astype(str).unique().tolist()]
    out["dataset"] = pd.Categorical(out["dataset"], categories=dataset_cat, ordered=True)
    out["method"] = pd.Categorical(out["method"], categories=METHOD_ORDER, ordered=True)
    out = out.sort_values(["dataset", "method"]).reset_index(drop=True)
    return out


# ============================================================
# PLOTTING
# ============================================================

def plot_overall_score_heatmap(ax, dataset_method_score: pd.DataFrame):
    pivot = dataset_method_score.pivot(index="dataset", columns="method", values="overall_score")
    pivot = pivot.reindex(
        index=[d for d in DATASET_ORDER if d in pivot.index],
        columns=[m for m in METHOD_ORDER if m in pivot.columns]
    )

    arr = pivot.to_numpy(dtype=float)
    im = ax.imshow(arr, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Overall score by dataset and method\nhigher = better")

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            txt = "nan" if not np.isfinite(val) else f"{val:.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)

    return im


def plot_violin_overall_scores(ax, dataset_method_score: pd.DataFrame):
    methods = [m for m in METHOD_ORDER if m in dataset_method_score["method"].astype(str).unique().tolist()]
    data = [
        dataset_method_score.loc[dataset_method_score["method"] == m, "overall_score"].dropna().to_numpy(dtype=float)
        for m in methods
    ]

    parts = ax.violinplot(data, positions=np.arange(len(methods)), showmeans=False, showmedians=True)

    for i, m in enumerate(methods):
        vals = data[i]
        jitter = np.linspace(-0.08, 0.08, max(len(vals), 1))
        ax.scatter(np.full(len(vals), i) + jitter[:len(vals)], vals, s=35, alpha=0.8)

    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("overall score")
    ax.set_title("Overall score distribution across datasets")
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.grid(alpha=0.25, axis="y")


def plot_method_summary_bars(ax, method_summary_df: pd.DataFrame):
    method_summary_df = method_summary_df.set_index("method").reindex(METHOD_ORDER).dropna(how="all").reset_index()

    ax.bar(method_summary_df["method"], method_summary_df["mean_overall_score"])
    ax.errorbar(
        np.arange(len(method_summary_df)),
        method_summary_df["mean_overall_score"],
        yerr=method_summary_df["sd_overall_score"],
        fmt="none",
        capsize=5,
        elinewidth=2,
    )
    ax.set_title("Mean overall score across datasets")
    ax.set_ylabel("higher = better")
    ax.tick_params(axis="x", rotation=20)
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.grid(alpha=0.25, axis="y")


def plot_contamination_panels(ax, df_long: pd.DataFrame, metric: str):
    methods = [m for m in METHOD_ORDER if m in df_long["method"].astype(str).unique().tolist()]
    datasets = [d for d in DATASET_ORDER if d in df_long["dataset"].astype(str).unique().tolist()]
    offsets = np.linspace(-0.22, 0.22, len(methods))

    sub = df_long[["dataset", "method", metric]].copy()
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")

    for j, method in enumerate(methods):
        xs = []
        ys = []
        for i, dataset in enumerate(datasets):
            val = sub.loc[(sub["dataset"] == dataset) & (sub["method"] == method), metric]
            if len(val) == 0 or pd.isna(val.iloc[0]):
                continue
            xs.append(i + offsets[j])
            ys.append(val.iloc[0])
        ax.scatter(xs, ys, s=55, alpha=0.9, label=method)

    ax.set_xticks(np.arange(len(datasets)))
    ax.set_xticklabels(datasets, rotation=60, ha="right")
    ax.grid(alpha=0.25, axis="y")

    if metric == "median_suspicious_oe":
        ax.set_title("median_suspicious_oe\n(lower = less coexpression contamination)")
    elif metric == "low_integrity_frac":
        ax.set_title("low_integrity_frac\n(lower = less spatial contamination)")
    else:
        ax.set_title(f"{metric}\n{metric_goal_label(metric)}")


def plot_key_metric_panels_pdf(df_long: pd.DataFrame, metrics: List[str], out_pdf: str):
    metrics = [m for m in metrics if m in df_long.columns and df_long[m].notna().any()]
    if len(metrics) == 0:
        return

    methods = [m for m in METHOD_ORDER if m in df_long["method"].astype(str).unique().tolist()]
    datasets = [d for d in DATASET_ORDER if d in df_long["dataset"].astype(str).unique().tolist()]

    ncols = 3
    nrows = math.ceil(len(metrics) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.8 * nrows), squeeze=False)
    axes = axes.ravel()
    offsets = np.linspace(-0.22, 0.22, len(methods))

    for ax, metric in zip(axes, metrics):
        sub = df_long[["dataset", "method", metric]].copy()
        sub[metric] = pd.to_numeric(sub[metric], errors="coerce")

        for j, method in enumerate(methods):
            xs = []
            ys = []
            for i, dataset in enumerate(datasets):
                val = sub.loc[(sub["dataset"] == dataset) & (sub["method"] == method), metric]
                if len(val) == 0 or pd.isna(val.iloc[0]):
                    continue
                xs.append(i + offsets[j])
                ys.append(val.iloc[0])

            ax.scatter(xs, ys, s=55, alpha=0.9, label=method if metric == metrics[0] else None)

        ax.set_xticks(np.arange(len(datasets)))
        ax.set_xticklabels(datasets, rotation=60, ha="right")
        ax.set_title(f"{metric}\n{metric_goal_label(metric)}")
        ax.grid(alpha=0.25, axis="y")

        if metric == "cell_count_ratio":
            ax.axhline(1.0, linestyle="--", linewidth=1)

    for k in range(len(metrics), len(axes)):
        fig.delaxes(axes[k])

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)

    fig.suptitle("Key benchmark metrics across datasets", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    with PdfPages(out_pdf) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_main_summary_pdf(
    df_long: pd.DataFrame,
    dataset_method_score: pd.DataFrame,
    method_summary_df: pd.DataFrame,
    out_pdf: str,
):
    with PdfPages(out_pdf) as pdf:
        # SINGLE PAGE ONLY (clean main figure)
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        ax1, ax2, ax3, ax4 = axes.ravel()

        # Top-left: overall score heatmap
        im = plot_overall_score_heatmap(ax1, dataset_method_score)
        fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

        # Top-right: violin distribution
        plot_violin_overall_scores(ax2, dataset_method_score)

        # Bottom-left: co-expression contamination
        plot_contamination_panels(ax3, df_long, "median_suspicious_oe")

        # Bottom-right: spatial contamination
        plot_contamination_panels(ax4, df_long, "low_integrity_frac")

        # Legend (shared)
        handles, labels = ax3.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)

        fig.suptitle("Main benchmark summary", fontsize=16)
        fig.tight_layout(rect=[0, 0, 1, 0.95])

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def plot_key_table_pdf(key_table_df: pd.DataFrame, out_pdf: str):
    if len(key_table_df) == 0:
        return

    cols = [
        "dataset",
        "method",
        "overall_score",
        "rank_within_dataset",
        "low_integrity_frac",
        "median_suspicious_oe",
        "median_mean_vsi",
        "median_spatial_purity",
        "cell_count_ratio",
    ]
    cols = [c for c in cols if c in key_table_df.columns]

    show = key_table_df[cols].copy()

    numeric_cols = [c for c in show.columns if c not in ["dataset", "method"]]
    for c in numeric_cols:
        show[c] = pd.to_numeric(show[c], errors="coerce").map(lambda x: "" if pd.isna(x) else f"{x:.3f}")

    rows_per_page = 18
    n_pages = math.ceil(len(show) / rows_per_page)

    with PdfPages(out_pdf) as pdf:
        for p in range(n_pages):
            chunk = show.iloc[p * rows_per_page:(p + 1) * rows_per_page].copy()

            fig, ax = plt.subplots(figsize=(16, 0.55 * len(chunk) + 2.4))
            ax.axis("off")

            tbl = ax.table(
                cellText=chunk.values,
                colLabels=chunk.columns,
                loc="center",
                cellLoc="center",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8)
            tbl.scale(1, 1.4)

            ax.set_title(f"Benchmark key table (page {p + 1}/{n_pages})", fontsize=14, pad=14)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(
        description="Main benchmarking across datasets for OurMethod, Baysor, and Proseg."
    )
    ap.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Dataset name and directory, e.g. 'Prostate patient 1=/path/to/out_dir'. Repeat for each dataset.",
    )
    ap.add_argument("--out_dir", required=True, help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    all_tables = []
    for spec in args.dataset:
        dataset_name, dataset_dir = parse_dataset_spec(spec)
        if dataset_name not in EXPECTED_CELLS:
            raise ValueError(
                f"Dataset '{dataset_name}' not found in EXPECTED_CELLS. "
                f"Known datasets: {list(EXPECTED_CELLS.keys())}"
            )
        df_dataset = load_one_dataset(dataset_name, dataset_dir)
        all_tables.append(df_dataset)

    df_long = pd.concat(all_tables, axis=0, ignore_index=True)

    df_long["dataset"] = pd.Categorical(
        df_long["dataset"],
        categories=[d for d in DATASET_ORDER if d in df_long["dataset"].astype(str).unique().tolist()],
        ordered=True,
    )
    df_long["method"] = pd.Categorical(
        df_long["method"],
        categories=[m for m in METHOD_ORDER if m in df_long["method"].astype(str).unique().tolist()],
        ordered=True,
    )
    df_long = df_long.sort_values(["dataset", "method"]).reset_index(drop=True)

    dataset_list = [d for d in DATASET_ORDER if d in df_long["dataset"].astype(str).unique().tolist()]
    method_list = [m for m in METHOD_ORDER if m in df_long["method"].astype(str).unique().tolist()]

    selected_metrics, coverage_df = select_complete_metrics(
        df_long=df_long,
        candidate_metrics=CANDIDATE_METRICS,
        datasets=dataset_list,
        methods=method_list,
    )

    overall_metrics = [m for m in OVERALL_SCORE_METRICS if m in selected_metrics]
    key_table_metrics = [m for m in KEY_TABLE_METRICS if m in selected_metrics]
    key_panel_metrics = [m for m in KEY_PANEL_METRICS if m in selected_metrics]

    merged_csv = os.path.join(args.out_dir, "benchmark_dataset_method_metrics.csv")
    coverage_csv = os.path.join(args.out_dir, "benchmark_metric_coverage.csv")
    df_long.to_csv(merged_csv, index=False)
    coverage_df.to_csv(coverage_csv, index=False)

    metric_score_long, dataset_method_score = compute_dataset_method_scores(df_long, overall_metrics)
    dataset_method_score_csv = os.path.join(args.out_dir, "benchmark_dataset_method_overall_scores.csv")
    metric_score_long_csv = os.path.join(args.out_dir, "benchmark_metric_score_long.csv")
    dataset_method_score.to_csv(dataset_method_score_csv, index=False)
    metric_score_long.to_csv(metric_score_long_csv, index=False)

    method_summary_df = compute_method_summary(dataset_method_score)
    method_summary_csv = os.path.join(args.out_dir, "benchmark_method_summary.csv")
    method_summary_df.to_csv(method_summary_csv, index=False)

    key_table_df = build_key_table(df_long, dataset_method_score, key_table_metrics)
    key_table_csv = os.path.join(args.out_dir, "benchmark_key_table.csv")
    key_table_df.to_csv(key_table_csv, index=False)

    main_summary_pdf = os.path.join(args.out_dir, "benchmark_main_summary.pdf")
    key_metric_panels_pdf = os.path.join(args.out_dir, "benchmark_key_metric_panels.pdf")
    key_table_pdf = os.path.join(args.out_dir, "benchmark_key_table.pdf")

    plot_main_summary_pdf(
        df_long=df_long,
        dataset_method_score=dataset_method_score,
        method_summary_df=method_summary_df,
        out_pdf=main_summary_pdf,
    )
    plot_key_metric_panels_pdf(
        df_long=df_long,
        metrics=key_panel_metrics,
        out_pdf=key_metric_panels_pdf,
    )
    plot_key_table_pdf(
        key_table_df=key_table_df,
        out_pdf=key_table_pdf,
    )

    txt_path = os.path.join(args.out_dir, "benchmark_report.txt")
    with open(txt_path, "w") as f:
        f.write("Main benchmark report\n")
        f.write("=" * 60 + "\n\n")

        f.write("Datasets included:\n")
        for d in dataset_list:
            f.write(f"  - {d} (expected_cells={EXPECTED_CELLS[d]})\n")

        f.write("\nMetrics complete across all datasets and methods:\n")
        for m in selected_metrics:
            f.write(f"  - {m} ({metric_goal_label(m)})\n")

        f.write("\nMetrics used for overall score:\n")
        for m in overall_metrics:
            f.write(f"  - {m}\n")

        f.write("\nMetrics used for key table:\n")
        for m in key_table_metrics:
            f.write(f"  - {m}\n")

        f.write("\nMethod summary:\n")
        f.write(method_summary_df.to_string(index=False))
        f.write("\n")

        f.write("\nDataset-method overall scores:\n")
        f.write(dataset_method_score.to_string(index=False))
        f.write("\n")

    print("Saved:", merged_csv)
    print("Saved:", coverage_csv)
    print("Saved:", metric_score_long_csv)
    print("Saved:", dataset_method_score_csv)
    print("Saved:", method_summary_csv)
    print("Saved:", key_table_csv)
    print("Saved:", main_summary_pdf)
    print("Saved:", key_metric_panels_pdf)
    print("Saved:", key_table_pdf)
    print("Saved:", txt_path)

    print("\n=== Method summary ===")
    print(method_summary_df if len(method_summary_df) else "No method summary available.")


if __name__ == "__main__":
    main()