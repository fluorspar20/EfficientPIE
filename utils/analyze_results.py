"""
analyze_results.py
==================
Reads the CSV produced by run_inference.py and produces a comprehensive
set of plots + stratified summary tables characterising EfficientPIE's
behaviour on the test set. Designed to surface weaknesses: where the
model fails, under what conditions, and how confidently.

Produces, under --output-dir:

    tables/
        overall_metrics.csv
        scale_bins.csv
        aspect_bins.csv
        position_bins.csv
        occlusion_bins.csv
        per_video_errors.csv
        calibration_table.csv

    plots/
        01_confusion_matrix.png
        02_roc_curve.png
        03_pr_curve.png
        04_confidence_hist.png
        05_calibration.png
        06_scale_accuracy_curve.png
        07_scale_scatter.png
        08_scale_confidence_boxplot.png
        09_aspect_accuracy.png
        10_spatial_error_heatmap.png
        11_occlusion_accuracy.png
        12_scale_x_occlusion_heatmap.png
        13_per_video_error_bar.png
        14_margin_distribution.png
        15_class_conditional_scale.png

    failure_cases/
        top_N_worst_false_positives.csv
        top_N_worst_false_negatives.csv

Usage:
    python analyze_results.py --csv results.csv --output-dir analysis_out
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score,
)


# Consistent plot styling
mpl.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "figure.autolayout": True,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def metrics_block(df, label_col="label", pred_col="prediction"):
    if len(df) == 0:
        return dict(n=0, accuracy=np.nan, precision=np.nan, recall=np.nan,
                    f1=np.nan, n_pos=0, n_neg=0)
    y = df[label_col].values
    p = df[pred_col].values
    return dict(
        n=len(df),
        accuracy=accuracy_score(y, p),
        precision=precision_score(y, p, zero_division=0),
        recall=recall_score(y, p, zero_division=0),
        f1=f1_score(y, p, zero_division=0),
        n_pos=int((y == 1).sum()),
        n_neg=int((y == 0).sum()),
    )


def safe_qcut(series, q, labels):
    """qcut that falls back to equal-width bins if data has too many duplicates."""
    try:
        return pd.qcut(series, q=q, labels=labels, duplicates="drop")
    except ValueError:
        return pd.cut(series, bins=q, labels=labels)


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Individual analyses
# -----------------------------------------------------------------------------
def overall_metrics(df, out_dir):
    m = metrics_block(df)
    pd.DataFrame([m]).to_csv(out_dir / "tables" / "overall_metrics.csv", index=False)

    # Confusion matrix
    cm = confusion_matrix(df["label"], df["prediction"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["not-crossing", "crossing"])
    ax.set_yticklabels(["not-crossing", "crossing"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (n={len(df)}, acc={m['accuracy']:.3f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax)
    fig.savefig(out_dir / "plots" / "01_confusion_matrix.png")
    plt.close(fig)
    return m


def roc_and_pr(df, out_dir):
    y = df["label"].values
    s = df["prob_cross"].values

    fpr, tpr, _ = roc_curve(y, s)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.savefig(out_dir / "plots" / "02_roc_curve.png")
    plt.close(fig)

    prec, rec, _ = precision_recall_curve(y, s)
    pr_auc = auc(rec, prec)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(rec, prec, lw=2, label=f"AUC = {pr_auc:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend(loc="lower left")
    fig.savefig(out_dir / "plots" / "03_pr_curve.png")
    plt.close(fig)


def confidence_analysis(df, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0.5, 1.0, 26)
    ax.hist(df.loc[df["correct"] == 1, "confidence"], bins=bins,
            alpha=0.65, label="Correct", color="#2E8B57")
    ax.hist(df.loc[df["correct"] == 0, "confidence"], bins=bins,
            alpha=0.65, label="Incorrect", color="#B22222")
    ax.set_xlabel("Prediction Confidence (max-softmax)")
    ax.set_ylabel("Count")
    ax.set_title("Confidence distribution: correct vs incorrect predictions")
    ax.legend()
    fig.savefig(out_dir / "plots" / "04_confidence_hist.png")
    plt.close(fig)

    # Margin distribution (|p_cross - p_notcross|)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(df.loc[df["correct"] == 1, "margin"], bins=30,
            alpha=0.65, label="Correct", color="#2E8B57")
    ax.hist(df.loc[df["correct"] == 0, "margin"], bins=30,
            alpha=0.65, label="Incorrect", color="#B22222")
    ax.set_xlabel("Margin |P(crossing) − P(not-crossing)|")
    ax.set_ylabel("Count")
    ax.set_title("Decision margin: how decisive are wrong predictions?")
    ax.legend()
    fig.savefig(out_dir / "plots" / "14_margin_distribution.png")
    plt.close(fig)


def calibration(df, out_dir, n_bins=10):
    """Reliability diagram: predicted confidence vs empirical accuracy."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    df = df.copy()
    df["conf_bin"] = pd.cut(df["prob_cross"], bins, include_lowest=True)

    rows = []
    for interval, sub in df.groupby("conf_bin", observed=True):
        if len(sub) == 0: continue
        rows.append({
            "bin_lo": interval.left, "bin_hi": interval.right,
            "mean_pred": sub["prob_cross"].mean(),
            "empirical_rate": (sub["label"] == 1).mean(),
            "count": len(sub),
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "tables" / "calibration_table.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(tab["mean_pred"], tab["empirical_rate"], "o-",
            lw=2, markersize=8, color="#1f4e7a", label="Model")
    # Size markers by count
    for _, r in tab.iterrows():
        ax.annotate(f"n={int(r['count'])}",
                    (r["mean_pred"], r["empirical_rate"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax.set_xlabel("Mean predicted P(crossing)")
    ax.set_ylabel("Empirical crossing rate")
    ax.set_title("Calibration / Reliability Diagram")
    ax.legend()
    fig.savefig(out_dir / "plots" / "05_calibration.png")
    plt.close(fig)


def scale_analysis(df, out_dir):
    """The headline analysis: does accuracy drop for small / distant pedestrians?"""
    df = df.copy()
    # Quartile bins over bbox_area, plus a fixed-threshold view for absolute numbers
    df["area_q"] = safe_qcut(df["bbox_area"], 5,
                             labels=["Q1 (smallest)", "Q2", "Q3", "Q4", "Q5 (largest)"])

    rows = []
    for bin_name, sub in df.groupby("area_q", observed=True):
        m = metrics_block(sub)
        rows.append({
            "bin": str(bin_name),
            "area_min": sub["bbox_area"].min(),
            "area_max": sub["bbox_area"].max(),
            "mean_conf": sub["confidence"].mean(),
            **m,
        })
    scale_tab = pd.DataFrame(rows)
    scale_tab.to_csv(out_dir / "tables" / "scale_bins.csv", index=False)

    # --- Plot 06: accuracy & F1 as a function of bbox-area bin ---
    fig, ax1 = plt.subplots(figsize=(8, 5))
    x = range(len(scale_tab))
    ax1.bar(x, scale_tab["accuracy"], color="#1f4e7a", alpha=0.85, label="Accuracy")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(scale_tab["bin"], rotation=15)
    ax1.set_ylabel("Accuracy", color="#1f4e7a")
    ax1.set_ylim(0, 1.05)
    ax1.tick_params(axis="y", labelcolor="#1f4e7a")
    for i, (a, n) in enumerate(zip(scale_tab["accuracy"], scale_tab["n"])):
        ax1.text(i, a + 0.01, f"{a:.3f}\n(n={n})", ha="center", fontsize=8)

    ax2 = ax1.twinx()
    ax2.plot(x, scale_tab["f1"], "o-", color="#B22222", lw=2, label="F1")
    ax2.plot(x, scale_tab["mean_conf"], "s--", color="#2E8B57", lw=2,
             label="Mean confidence")
    ax2.set_ylabel("F1 / Confidence", color="#B22222")
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(axis="y", labelcolor="#B22222")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    ax1.set_xlabel("Bounding-box area quintile (proxy for distance)")
    ax1.set_title("Scale analysis: performance vs pedestrian bbox area")
    fig.savefig(out_dir / "plots" / "06_scale_accuracy_curve.png")
    plt.close(fig)

    # --- Plot 07: scatter of bbox-area vs correctness ---
    fig, ax = plt.subplots(figsize=(8, 5))
    # Log scale handles huge dynamic range in area
    ax.scatter(df.loc[df["correct"] == 1, "bbox_area"],
               df.loc[df["correct"] == 1, "confidence"],
               c="#2E8B57", s=10, alpha=0.4, label="Correct")
    ax.scatter(df.loc[df["correct"] == 0, "bbox_area"],
               df.loc[df["correct"] == 0, "confidence"],
               c="#B22222", s=14, alpha=0.6, label="Incorrect")
    ax.set_xscale("log")
    ax.set_xlabel("Bounding-box area (px², log scale)")
    ax.set_ylabel("Prediction confidence")
    ax.set_title("Per-sample scatter: area vs confidence, coloured by correctness")
    ax.legend()
    fig.savefig(out_dir / "plots" / "07_scale_scatter.png")
    plt.close(fig)

    # --- Plot 08: confidence boxplot by bin ---
    fig, ax = plt.subplots(figsize=(8, 5))
    data_by_bin = [
        df.loc[df["area_q"] == b, "confidence"].values
        for b in scale_tab["bin"]
    ]
    bp = ax.boxplot(data_by_bin, labels=scale_tab["bin"], showfliers=False,
                    patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#1f4e7a"); patch.set_alpha(0.6)
    ax.set_xlabel("Bounding-box area quintile")
    ax.set_ylabel("Prediction confidence")
    ax.set_title("Confidence distribution by pedestrian scale")
    plt.setp(ax.get_xticklabels(), rotation=15)
    fig.savefig(out_dir / "plots" / "08_scale_confidence_boxplot.png")
    plt.close(fig)

    # --- Plot 15: class-conditional scale distribution ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for lab, color, name in [(0, "#B22222", "not-crossing"),
                             (1, "#2E8B57", "crossing")]:
        vals = df.loc[df["label"] == lab, "bbox_area"].values
        if len(vals) == 0: continue
        ax.hist(vals, bins=50, alpha=0.55, label=name, color=color)
    ax.set_xscale("log")
    ax.set_xlabel("Bounding-box area (px², log scale)")
    ax.set_ylabel("Count")
    ax.set_title("Pedestrian scale distribution by ground-truth class")
    ax.legend()
    fig.savefig(out_dir / "plots" / "15_class_conditional_scale.png")
    plt.close(fig)


def aspect_analysis(df, out_dir):
    df = df.copy()
    df["aspect_q"] = safe_qcut(df["bbox_aspect"], 4,
                               labels=["short/wide", "normal-low",
                                       "normal-high", "tall/narrow"])
    rows = []
    for bin_name, sub in df.groupby("aspect_q", observed=True):
        m = metrics_block(sub)
        rows.append({
            "bin": str(bin_name),
            "aspect_min": sub["bbox_aspect"].min(),
            "aspect_max": sub["bbox_aspect"].max(),
            **m,
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "tables" / "aspect_bins.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(len(tab))
    ax.bar(x, tab["accuracy"], color="#1f4e7a", alpha=0.85)
    ax.set_xticks(list(x)); ax.set_xticklabels(tab["bin"])
    for i, (a, n) in enumerate(zip(tab["accuracy"], tab["n"])):
        ax.text(i, a + 0.01, f"{a:.3f}\n(n={n})", ha="center", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by bbox aspect ratio (height/width)\n"
                 "sitting vs standing posture proxy")
    fig.savefig(out_dir / "plots" / "09_aspect_accuracy.png")
    plt.close(fig)


def spatial_analysis(df, out_dir, grid=(8, 8)):
    """2D heatmap of error rate over the image plane."""
    gh, gw = grid
    err_sum = np.zeros((gh, gw))
    count = np.zeros((gh, gw))

    for _, r in df.iterrows():
        cx, cy = r["bbox_cx_rel"], r["bbox_cy_rel"]
        gx = min(int(cx * gw), gw - 1)
        gy = min(int(cy * gh), gh - 1)
        err_sum[gy, gx] += (1 - r["correct"])
        count[gy, gx] += 1

    err_rate = np.where(count > 0, err_sum / np.maximum(count, 1), np.nan)

    # Also compute and save a per-quadrant table
    qrows = []
    df = df.copy()
    df["x_bin"] = pd.cut(df["bbox_cx_rel"], [0, 1/3, 2/3, 1.01],
                        labels=["left", "center", "right"])
    df["y_bin"] = pd.cut(df["bbox_cy_rel"], [0, 1/3, 2/3, 1.01],
                        labels=["top", "middle", "bottom"])
    for (x_b, y_b), sub in df.groupby(["x_bin", "y_bin"], observed=True):
        m = metrics_block(sub)
        qrows.append({"x_bin": str(x_b), "y_bin": str(y_b), **m})
    pd.DataFrame(qrows).to_csv(out_dir / "tables" / "position_bins.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(err_rate, cmap="Reds", vmin=0,
                   vmax=np.nanpercentile(err_rate, 95) if np.isfinite(err_rate).any() else 1)
    ax.set_title("Error-rate heatmap across image plane\n"
                 "(pedestrian centre-of-bbox position)")
    ax.set_xlabel("Horizontal position →")
    ax.set_ylabel("Vertical position ↓")
    # Overlay counts
    for i in range(gh):
        for j in range(gw):
            if count[i, j] > 0:
                ax.text(j, i, f"{int(count[i, j])}", ha="center", va="center",
                        fontsize=7, color="black")
    fig.colorbar(im, ax=ax, label="Error rate")
    fig.savefig(out_dir / "plots" / "10_spatial_error_heatmap.png")
    plt.close(fig)


def occlusion_analysis(df, out_dir):
    if (df["occlusion"] < 0).all():
        print("No occlusion labels found, skipping occlusion analysis.")
        return
    df = df[df["occlusion"] >= 0].copy()
    occ_map = {0: "none", 1: "partial", 2: "full"}
    df["occ_label"] = df["occlusion"].map(occ_map).fillna(df["occlusion"].astype(str))

    rows = []
    for name, sub in df.groupby("occ_label", observed=True):
        m = metrics_block(sub)
        rows.append({"occlusion": name, "mean_conf": sub["confidence"].mean(), **m})
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "tables" / "occlusion_bins.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = range(len(tab))
    ax.bar(x, tab["accuracy"], color="#1f4e7a", alpha=0.85)
    ax.set_xticks(list(x)); ax.set_xticklabels(tab["occlusion"])
    for i, (a, n) in enumerate(zip(tab["accuracy"], tab["n"])):
        ax.text(i, a + 0.01, f"{a:.3f}\n(n={n})", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs occlusion level (JAAD annotations)")
    fig.savefig(out_dir / "plots" / "11_occlusion_accuracy.png")
    plt.close(fig)


def scale_x_occlusion(df, out_dir):
    if (df["occlusion"] < 0).all():
        return
    df = df[df["occlusion"] >= 0].copy()
    df["area_q"] = safe_qcut(df["bbox_area"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    occ_map = {0: "none", 1: "partial", 2: "full"}
    df["occ_label"] = df["occlusion"].map(occ_map).fillna(df["occlusion"].astype(str))

    pivot_acc = df.pivot_table(
        index="occ_label", columns="area_q",
        values="correct", aggfunc="mean"
    )
    pivot_n = df.pivot_table(
        index="occ_label", columns="area_q",
        values="correct", aggfunc="count"
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pivot_acc.values, cmap="RdYlGn", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(range(pivot_acc.shape[1]))
    ax.set_xticklabels(pivot_acc.columns)
    ax.set_yticks(range(pivot_acc.shape[0]))
    ax.set_yticklabels(pivot_acc.index)
    ax.set_xlabel("Bbox area quartile →")
    ax.set_ylabel("Occlusion level")
    ax.set_title("Accuracy jointly stratified by scale and occlusion")
    for i in range(pivot_acc.shape[0]):
        for j in range(pivot_acc.shape[1]):
            val = pivot_acc.values[i, j]
            n = pivot_n.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}\n(n={int(n)})",
                        ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="Accuracy")
    fig.savefig(out_dir / "plots" / "12_scale_x_occlusion_heatmap.png")
    plt.close(fig)


def per_video(df, out_dir, top_n=15):
    rows = []
    for vid, sub in df.groupby("video"):
        m = metrics_block(sub)
        rows.append({"video": vid, **m})
    tab = pd.DataFrame(rows).sort_values("accuracy")
    tab.to_csv(out_dir / "tables" / "per_video_errors.csv", index=False)

    # Bar chart of worst-N videos
    worst = tab.head(top_n)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(worst["video"], worst["accuracy"], color="#B22222", alpha=0.8)
    for i, (a, n) in enumerate(zip(worst["accuracy"], worst["n"])):
        ax.text(a + 0.01, i, f"{a:.2f} (n={n})", va="center", fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy")
    ax.set_title(f"Worst {top_n} videos by accuracy")
    fig.savefig(out_dir / "plots" / "13_per_video_error_bar.png")
    plt.close(fig)


def failure_cases(df, out_dir, top_n=30):
    """Export the top-N most-confident wrong predictions for each error type."""
    wrong = df[df["correct"] == 0].copy().sort_values("confidence", ascending=False)

    fp = wrong[(wrong["label"] == 0) & (wrong["prediction"] == 1)].head(top_n)
    fn = wrong[(wrong["label"] == 1) & (wrong["prediction"] == 0)].head(top_n)

    fp.to_csv(out_dir / "failure_cases" / f"top_{top_n}_worst_false_positives.csv",
              index=False)
    fn.to_csv(out_dir / "failure_cases" / f"top_{top_n}_worst_false_negatives.csv",
              index=False)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main(args):
    df = pd.read_csv(args.csv)
    print(f"Loaded {len(df)} rows from {args.csv}")
    print(f"Label counts: {df['label'].value_counts().to_dict()}")

    out = Path(args.output_dir)
    ensure_dir(out / "plots")
    ensure_dir(out / "tables")
    ensure_dir(out / "failure_cases")

    m = overall_metrics(df, out)
    print(f"Overall: acc={m['accuracy']:.4f}, f1={m['f1']:.4f}, "
          f"precision={m['precision']:.4f}, recall={m['recall']:.4f}")

    roc_and_pr(df, out)
    confidence_analysis(df, out)
    calibration(df, out)
    scale_analysis(df, out)
    aspect_analysis(df, out)
    spatial_analysis(df, out)
    occlusion_analysis(df, out)
    scale_x_occlusion(df, out)
    per_video(df, out)
    failure_cases(df, out)

    print(f"\nAll outputs written under: {out.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True,
                        help="Path to results.csv produced by run_inference.py")
    parser.add_argument("--output-dir", type=str, default="analysis_out")
    args = parser.parse_args()
    main(args)