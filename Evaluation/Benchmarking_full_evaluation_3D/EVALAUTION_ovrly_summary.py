#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import math
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# CONFIG
# ============================================================

ROOT_DIR = Path("../downstream_task1")
OUTPUT_PDF = ROOT_DIR / "segmentation_metrics_scatter_selected_datasets.pdf"
CSV_NAME = "segmentation_comparison_summary.csv"

# Only these folders are used
TARGET_DATASET_FOLDERS = [
    "EVALUATION_colon_dataset",
    "EVALUATION_lung_dataset",
    "EVALUATION_prostate_1_dataset",
    "EVALUATION_brain_1_dataset",
    "EVALUATION_brain_2_dataset",
    "EVALUATION_brain_3_dataset",
    "EVALUATION_prostate_2_dataset",
    "EVALUATION_liver_dataset",
]

# Dataset labels and order for plotting
DATASET_LABEL_MAP = {
    "EVALUATION_colon_dataset": "Colon-P1",
    "EVALUATION_lung_dataset": "Lung-P1",
    "EVALUATION_prostate_1_dataset": "Prostate-P1",
    "EVALUATION_brain_1_dataset": "Brain-R1",
    "EVALUATION_brain_2_dataset": "Brain-R2",
    "EVALUATION_brain_3_dataset": "Brain-R3",
    "EVALUATION_prostate_2_dataset": "Prostate-P2",
    "EVALUATION_liver_dataset": "Liver-P1",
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
]

# Match your benchmark code
METHOD_ALIASES = {
    "A_model": "OurMethod",
    "OurMethod": "OurMethod",
    "B_baysor": "Baysor",
    "Baysor": "Baysor",
    "C_proseg": "Proseg",
    "Proseg": "Proseg",
}
METHOD_ORDER = ["OurMethod", "Baysor", "Proseg"]

PREFERRED_METRICS = [
    "n_cells_pooled_thr(q=0.15)",
    "low_integrity_frac",
    "median_mean_vsi",
    "tx_weighted_mean_vsi",
    "median_mean_vsi_nTx>=50",
    "n_cells_nTx>=50",
]


# ============================================================
# HELPERS
# ============================================================

def prettify_metric_name(name: str) -> str:
    return (
        name.replace("_", " ")
        .replace("q=0.15", "q = 0.15")
        .replace(">=", "≥")
    )


def metric_goal_label(metric: str) -> str:
    lower = metric.lower()
    if "low_integrity_frac" in lower:
        return "lower = better"
    if "vsi" in lower:
        return "higher = better"
    if "n_cells" in lower:
        return "count"
    return ""


def infer_metric_type(metric_name: str) -> str:
    lower = metric_name.lower()
    if lower.startswith("n_") or "count" in lower or "cells" in lower:
        return "count"
    if "frac" in lower or "rate" in lower or "vsi" in lower:
        return "fraction"
    return "generic"


def format_value(value: float, metric_type: str) -> str:
    if pd.isna(value):
        return ""
    if metric_type == "count":
        return f"{int(round(value)):,}"
    if metric_type == "fraction":
        return f"{value:.3f}"
    return f"{value:.3g}"


def choose_metric_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"segmentation", "method", "dataset", "dataset_folder", "source_file"}
    metric_cols = []

    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            metric_cols.append(col)

    if not metric_cols:
        raise ValueError("No numeric metric columns found.")

    return metric_cols


# ============================================================
# LOADING
# ============================================================

def get_target_csv_files(root_dir: Path, folder_names: list[str], csv_name: str) -> list[Path]:
    csv_files = []
    missing = []

    for folder in folder_names:
        csv_path = root_dir / folder / csv_name
        if csv_path.exists():
            csv_files.append(csv_path)
        else:
            missing.append(csv_path)

    print("\nRequested CSV files:")
    for f in csv_files:
        print(f"  FOUND   {f}")

    if missing:
        print("\nMissing CSV files:")
        for f in missing:
            print(f"  MISSING {f}")

    if not csv_files:
        raise FileNotFoundError("None of the requested CSV files were found.")

    return csv_files


def load_selected_summaries(root_dir: Path, folder_names: list[str], csv_name: str) -> pd.DataFrame:
    files = get_target_csv_files(root_dir, folder_names, csv_name)

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)

            if "segmentation" not in df.columns:
                print(f"Skipping {f}: missing 'segmentation' column")
                continue

            folder_name = f.parent.name
            dataset_label = DATASET_LABEL_MAP.get(folder_name, folder_name)

            df["method"] = df["segmentation"].map(lambda x: METHOD_ALIASES.get(str(x), str(x)))
            df["dataset_folder"] = folder_name
            df["dataset"] = dataset_label
            df["source_file"] = str(f)

            dfs.append(df)
            print(f"Loaded: {f}")

        except Exception as e:
            print(f"Skipping {f} because of read error: {e}")

    if not dfs:
        raise ValueError("No valid CSV files could be loaded.")

    combined = pd.concat(dfs, ignore_index=True)
    combined["dataset"] = pd.Categorical(combined["dataset"], categories=DATASET_ORDER, ordered=True)
    combined["method"] = pd.Categorical(combined["method"], categories=METHOD_ORDER, ordered=True)
    combined = combined.sort_values(["dataset", "method"]).reset_index(drop=True)
    return combined


# ============================================================
# PLOTTING
# ============================================================

def add_title_page(pdf: PdfPages, metric_cols: list[str]) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(111)
    ax.axis("off")

    text = [
        "Segmentation Comparison Report",
        "",
        f"Root directory: {ROOT_DIR}",
        f"CSV used: {CSV_NAME}",
        "",
        "Dataset order:",
    ]
    text.extend([f"  - {d}" for d in DATASET_ORDER])
    text.extend([
        "",
        "Method order:",
        "  - OurMethod",
        "  - Baysor",
        "  - Proseg",
        "",
        "Metrics plotted:",
    ])
    text.extend([f"  - {m}" for m in metric_cols])

    ax.text(0.05, 0.95, "\n".join(text), va="top", ha="left", fontsize=13)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_metric_scatter_page(df: pd.DataFrame, metric: str, pdf: PdfPages) -> None:
    metric_type = infer_metric_type(metric)

    fig, ax = plt.subplots(figsize=(12, 6))

    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    method_to_color = {
        method: default_colors[i % len(default_colors)]
        for i, method in enumerate(METHOD_ORDER)
    }

    datasets = [d for d in DATASET_ORDER if d in df["dataset"].astype(str).unique().tolist()]
    methods = [m for m in METHOD_ORDER if m in df["method"].astype(str).unique().tolist()]
    offsets = pd.Series(
        [-0.22, 0.0, 0.22][:len(methods)],
        index=methods
    )

    sub = df[["dataset", "method", metric]].copy()
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")

    for method in methods:
        xs = []
        ys = []

        for i, dataset in enumerate(datasets):
            val = sub.loc[(sub["dataset"] == dataset) & (sub["method"] == method), metric]
            if len(val) == 0 or pd.isna(val.iloc[0]):
                continue
            xs.append(i + offsets[method])
            ys.append(val.iloc[0])

        ax.scatter(xs, ys, s=65, alpha=0.9, label=method, color=method_to_color[method])

    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets, rotation=60, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    subtitle = metric_goal_label(metric)
    if subtitle:
        ax.set_title(f"{metric}\n({subtitle})", fontsize=15)
    else:
        ax.set_title(metric, fontsize=15)

    ax.set_ylabel(prettify_metric_name(metric))

    if metric == "n_cells_pooled_thr(q=0.15)" or metric == "n_cells_nTx>=50":
        ax.ticklabel_format(axis="y", style="plain")

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    ax.legend(frameon=False, ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_to_pdf(df: pd.DataFrame, output_pdf: Path, metric_cols: list[str]) -> None:
    with PdfPages(output_pdf) as pdf:
        add_title_page(pdf, metric_cols)

        for metric in metric_cols:
            plot_metric_scatter_page(df, metric, pdf)

    print(f"\nSaved PDF report to:\n  {output_pdf}")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    df = load_selected_summaries(
        root_dir=ROOT_DIR,
        folder_names=TARGET_DATASET_FOLDERS,
        csv_name=CSV_NAME,
    )

    metric_cols = [m for m in PREFERRED_METRICS if m in df.columns]
    if not metric_cols:
        metric_cols = choose_metric_columns(df)

    print("\nDataset order used:")
    for d in DATASET_ORDER:
        print(f"  - {d}")

    print("\nMetrics to plot:")
    for m in metric_cols:
        print(f"  - {m}")

    plot_metrics_to_pdf(
        df=df,
        output_pdf=OUTPUT_PDF,
        metric_cols=metric_cols,
    )


if __name__ == "__main__":
    main()







# Times plot
import matplotlib
matplotlib.use("Agg")  # for headless / cluster environments

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

# --------------------------------------------------
# Output
# --------------------------------------------------
OUTPUT_PDF = "runtime_per_tile.pdf"

# --------------------------------------------------
# Data (minutes per tile)
# --------------------------------------------------
methods = ["OurMethod", "Baysor", "Proseg"]

means = [3, 7.5, 7.5]
mins = [1, 5, 5]
maxs = [5, 10, 10]

yerr_lower = np.array(means) - np.array(mins)
yerr_upper = np.array(maxs) - np.array(means)
yerr = [yerr_lower, yerr_upper]

# Match your color scheme
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]

# --------------------------------------------------
# Plot
# --------------------------------------------------
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(6, 4))

ax.bar(
    methods,
    means,
    yerr=yerr,
    capsize=6,
    color=colors,
    alpha=0.9
)

ax.set_ylabel("Minutes per tile")
ax.set_title("Runtime per tile\n(lower = faster)")

ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# Annotate ranges
for i, (mn, mx) in enumerate(zip(mins, maxs)):
    ax.text(i, mx + 0.3, f"{mn}-{mx}", ha="center", fontsize=9)

plt.tight_layout()

# --------------------------------------------------
# Save to PDF
# --------------------------------------------------
with PdfPages(OUTPUT_PDF) as pdf:
    pdf.savefig(fig, bbox_inches="tight")

plt.close(fig)

print(f"Saved PDF to: {OUTPUT_PDF}")






#Tiles plot
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

# --------------------------------------------------
# Output
# --------------------------------------------------
OUTPUT_PDF = "failed_tiles.pdf"

# --------------------------------------------------
# Raw data (rows = datasets)
# --------------------------------------------------
ours = np.array([0, 0, 0, 0, 0, 0, 0])
baysor = np.array([4, 0, 2, 3, 2, 0, 0])
baysor_proseg = np.array([4, 0, 2, 3, 3, 3, 1])

methods = ["OurMethod", "Baysor", "Baysor+Proseg"]
data = [ours, baysor, baysor_proseg]

# --------------------------------------------------
# Stats
# --------------------------------------------------
means = [d.mean() for d in data]
stds = [d.std() for d in data]

# Colors (match previous plots)
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][:3]

# --------------------------------------------------
# Plot
# --------------------------------------------------
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, ax = plt.subplots(figsize=(6, 4))

ax.bar(
    methods,
    means,
    yerr=stds,
    capsize=6,
    color=colors,
    alpha=0.9
)

ax.set_ylabel("Failed tiles")
ax.set_title("Failed Tiles per Method\n(lower = better)")

ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# Annotate mean values
for i, m in enumerate(means):
    ax.text(i, m + 0.15, f"{m:.1f}", ha="center", fontsize=9)

plt.tight_layout()

# --------------------------------------------------
# Save
# --------------------------------------------------
with PdfPages(OUTPUT_PDF) as pdf:
    pdf.savefig(fig, bbox_inches="tight")

plt.close(fig)

print(f"Saved PDF to: {OUTPUT_PDF}")