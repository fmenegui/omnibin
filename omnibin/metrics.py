import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, matthews_corrcoef, roc_curve,
    precision_recall_curve
)
from sklearn.calibration import calibration_curve
from matplotlib.backends.backend_pdf import PdfPages
from enum import Enum
from .utils import (
    ColorScheme, calculate_metrics_by_threshold, bootstrap_curves,
    calculate_optimal_threshold, calculate_metrics_summary,
    calculate_confidence_intervals, create_output_directories,
    plot_roc_pr_curves, plot_metrics_threshold, plot_confusion_matrix,
    plot_calibration, plot_metrics_summary, plot_prediction_distribution,
    plot_decision_curve, plot_expected_cost_curve, plot_risk_distribution,
    plot_info_page, plot_metrics_summary_points
)

def generate_binary_classification_report(
    y_true,
    y_scores,
    output_path="omnibin_report.pdf",
    n_bootstrap=1000,
    random_seed=42,
    dpi=300,
    color_scheme=ColorScheme.DEFAULT,
    decision_threshold=None,
    cost_fp=1.0,
    cost_fn=1.0,
    preserve_prevalence=True,
    extra_threshold=None,
):
    # Set random seed for reproducibility
    if random_seed is not None:
        np.random.seed(random_seed)
    
    # Set DPI for all figures
    plt.rcParams['figure.dpi'] = dpi
    
    # Get color scheme
    colors = color_scheme.value

    # Calculate metrics and optimal threshold
    metrics_df = calculate_metrics_by_threshold(y_true, y_scores)
    best_thresh = calculate_optimal_threshold(y_true, y_scores)
    # allow user-defined decision threshold (else optimal)
    decision_thresh = best_thresh if decision_threshold is None else decision_threshold

    metrics_summary = calculate_metrics_summary(y_true, y_scores, decision_thresh, cost_fp=cost_fp, cost_fn=cost_fn, criterion_label="optimal ROC Youden")
    conf_intervals = calculate_confidence_intervals(y_true, y_scores, decision_thresh, n_bootstrap, preserve_prevalence=preserve_prevalence)

    # Create output directories
    plots_dir = create_output_directories(output_path)

    # Calculate confidence intervals for curves
    tpr_ci, precision_ci, common_fpr, common_recall = bootstrap_curves(y_true, y_scores, n_boot=n_bootstrap, preserve_prevalence=preserve_prevalence)

    # Create simple chapter divider pages as text figures
    def chapter_page(title):
        plt.figure(figsize=(8.5, 11), dpi=dpi)
        plt.axis("off")
        plt.text(0.05, 0.9, title, fontsize=22, fontweight="bold")
        plt.savefig(os.path.join(plots_dir, f"{title.lower().replace(' ', '_')}.png"), dpi=dpi, bbox_inches='tight')
        return plt.gcf()

    snapshots = [
        (0.5, "Fixed 0.5"),
        (y_true.mean(), "Prevalence"),
        (best_thresh, "Youden"),
    ]
    if extra_threshold is not None:
        snapshots.append((float(extra_threshold), "Manual"))

    from .utils import plot_threshold_snapshots, generate_threshold_tables_and_cms

    with PdfPages(output_path) as pdf:
        plots = [
            plot_info_page(y_true.mean(), decision_thresh, metrics_summary.get("_threshold_info", {}).get("criterion", "optimal ROC Youden"), dpi, plots_dir),
            chapter_page("Discrimination"),
            plot_roc_pr_curves(y_true, y_scores, tpr_ci, precision_ci, common_fpr, common_recall, colors, dpi, plots_dir),
            plot_prediction_distribution(y_true, y_scores, decision_thresh, colors, dpi, plots_dir, criterion_label="Optimal (Youden)"),
            chapter_page("Threshold Analysis"),
            plot_metrics_threshold(metrics_df, colors, dpi, plots_dir),
            plot_confusion_matrix(y_true, y_scores, decision_thresh, colors, dpi, plots_dir, title="Confusion Matrix (Youden)"),
            plot_threshold_snapshots(y_true, y_scores, snapshots, colors, dpi, plots_dir)[0],
            chapter_page("Calibration"),
            plot_calibration(y_true, y_scores, colors, dpi, plots_dir),
            plot_risk_distribution(y_true, y_scores, colors, dpi, plots_dir),
            chapter_page("Overall Performance"),
            plot_metrics_summary(metrics_summary, conf_intervals, dpi, plots_dir),
            chapter_page("Clinical Utility"),
            plot_decision_curve(y_true, y_scores, colors, dpi, plots_dir),
            plot_expected_cost_curve(y_true, y_scores, colors, dpi, plots_dir, cost_fp=cost_fp, cost_fn=cost_fn)
        ]

        if extra_threshold is not None:
            extra = float(extra_threshold)
            extra_summary = calculate_metrics_summary(
                y_true, y_scores, extra, cost_fp=cost_fp, cost_fn=cost_fn, criterion_label="manual"
            )
            plots.extend([
                chapter_page(f"Manual Threshold ({extra:.3f})"),
                plot_confusion_matrix(y_true, y_scores, extra, colors, dpi, plots_dir, title="Confusion Matrix (Manual)", filename="confusion_matrix_manual.pdf.png"),
                plot_prediction_distribution(y_true, y_scores, extra, colors, dpi, plots_dir, criterion_label="Manual"),
                plot_metrics_summary_points(extra_summary, dpi, plots_dir, filename="manual_metrics_summary_points.png")[0],
            ])

        # add threshold-based tables/Cms for fixed set into PDF
        tbls, cms = generate_threshold_tables_and_cms(
            y_true,
            y_scores,
            [
                (0.5, "Fixed 0.5", "t05"),
                (y_true.mean(), "Prevalence", "tprev"),
                (best_thresh, "Youden", "tyouden"),
                (
                    float(extra_threshold) if extra_threshold is not None else best_thresh,
                    "Manual" if extra_threshold is not None else "Manual (not set)",
                    "tmanual",
                ),
            ],
            colors,
            dpi,
            plots_dir,
        )

        def image_page(img_path, title):
            fig = plt.figure(figsize=(8, 6), dpi=dpi)
            plt.axis("off")
            img = plt.imread(img_path)
            plt.imshow(img)
            plt.title(title, fontsize=14)
            return fig

        for label in ["Fixed 0.5", "Prevalence", "Youden", "Manual" if extra_threshold is not None else "Manual (not set)"]:
            plots.append(image_page(cms[label], f"Confusion Matrix - {label}"))
            plots.append(image_page(tbls[label], f"Threshold Metrics - {label}"))

        for plot in plots:
            pdf.savefig(plot, dpi=dpi)
            plt.close(plot)

    return output_path
