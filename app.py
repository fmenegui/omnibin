import gradio as gr
import pandas as pd
import numpy as np
import os
import shutil
import json
from omnibin import (
    generate_binary_classification_report, ColorScheme,
    generate_regression_report, RegressionColorScheme,
    generate_segmentation_report, SegmentationColorScheme,
    generate_detection_report, DetectionColorScheme
)
from omnibin.utils import (
    calculate_metrics_summary,
    plot_metrics_summary_points,
    plot_confusion_matrix,
    plot_prediction_distribution,
    plot_threshold_snapshots,
    generate_threshold_tables_and_cms,
    calculate_optimal_threshold
)

# Define directories
RESULTS_DIR = "/tmp/results"
EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "data", "examples")

# Map string color schemes to enum values
CLASSIFICATION_COLOR_SCHEME_MAP = {
    "DEFAULT": ColorScheme.DEFAULT,
    "MONOCHROME": ColorScheme.MONOCHROME,
    "VIBRANT": ColorScheme.VIBRANT
}

REGRESSION_COLOR_SCHEME_MAP = {
    "DEFAULT": RegressionColorScheme.DEFAULT,
    "MONOCHROME": RegressionColorScheme.MONOCHROME,
    "VIBRANT": RegressionColorScheme.VIBRANT
}

SEGMENTATION_COLOR_SCHEME_MAP = {
    "DEFAULT": SegmentationColorScheme.DEFAULT,
    "MONOCHROME": SegmentationColorScheme.MONOCHROME,
    "VIBRANT": SegmentationColorScheme.VIBRANT
}

DETECTION_COLOR_SCHEME_MAP = {
    "DEFAULT": DetectionColorScheme.DEFAULT,
    "MONOCHROME": DetectionColorScheme.MONOCHROME,
    "VIBRANT": DetectionColorScheme.VIBRANT
}


def update_classification_threshold(y_true, y_pred, color_scheme, dpi, plots_dir, threshold_slider, threshold_text):
    """Update threshold-based outputs without rerunning bootstrap."""
    if y_true is None or y_pred is None:
        raise ValueError("Please generate a report first.")
    decision_threshold = None
    if threshold_text not in (None, ""):
        try:
            decision_threshold = float(threshold_text)
        except ValueError:
            decision_threshold = None
    if decision_threshold is None:
        decision_threshold = float(threshold_slider)
    if not 0 <= decision_threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    import numpy as np
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    color_scheme_enum = CLASSIFICATION_COLOR_SCHEME_MAP[color_scheme]

    metrics_summary = calculate_metrics_summary(
        y_true_arr, y_pred_arr, decision_threshold, criterion_label="manual"
    )
    _, summary_path = plot_metrics_summary_points(
        metrics_summary, dpi, plots_dir, filename="metrics_summary_points.png"
    )
    # update manual CM / table
    plot_confusion_matrix(
        y_true_arr, y_pred_arr, decision_threshold, color_scheme_enum.value, dpi, plots_dir,
        title="Confusion Matrix (Manual)", filename="confusion_matrix_tmanual.png"
    )
    _, manual_tbl_path = plot_metrics_summary_points(
        metrics_summary, dpi, plots_dir, filename="metrics_summary_points_tmanual.png"
    )
    plot_prediction_distribution(
        y_true_arr, y_pred_arr, decision_threshold, color_scheme_enum.value, dpi, plots_dir, criterion_label="Manual"
    )
    snapshots = [
        (0.5, "Fixed 0.5"),
        (float(y_true_arr.mean()), "Prevalence"),
        (float(calculate_optimal_threshold(y_true_arr, y_pred_arr)), "Youden"),
        (float(decision_threshold), "Manual"),
    ]
    plot_threshold_snapshots(y_true_arr, y_pred_arr, snapshots, color_scheme_enum.value, dpi, plots_dir)

    threshold_text_out = f"Using threshold = {decision_threshold:.3f} (user-set)"
    return (
        summary_path,
        os.path.join(plots_dir, "confusion_matrix_tmanual.png"),
        os.path.join(plots_dir, "metrics_summary_points_tmanual.png"),
        os.path.join(plots_dir, "threshold_snapshots.png"),
        threshold_text_out,
        decision_threshold
    )


def clean_results_dir():
    """Clean up results directory"""
    if os.path.exists(RESULTS_DIR):
        shutil.rmtree(RESULTS_DIR)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def process_classification_csv(csv_file, n_bootstrap=1000, dpi=72, color_scheme="DEFAULT", manual_threshold=None, preserve_prevalence=True):
    """Process binary classification data"""
    if csv_file is None:
        raise ValueError("No CSV file uploaded. Please upload a file before generating the report.")
    color_scheme_enum = CLASSIFICATION_COLOR_SCHEME_MAP[color_scheme]

    df = pd.read_csv(csv_file.name)

    required_columns = ['y_true', 'y_pred']
    if not all(col in df.columns for col in required_columns):
        raise ValueError("CSV file must contain 'y_true' and 'y_pred' columns")

    clean_results_dir()

    report_path = generate_binary_classification_report(
        y_true=df['y_true'].values,
        y_scores=df['y_pred'].values,
        output_path=os.path.join(RESULTS_DIR, "classification_report.pdf"),
        n_bootstrap=n_bootstrap,
        random_seed=42,
        dpi=dpi,
        color_scheme=color_scheme_enum,
        preserve_prevalence=preserve_prevalence,
        extra_threshold=manual_threshold
    )

    plots_dir = os.path.join(RESULTS_DIR, "plots")
    roc_pr_path = os.path.join(plots_dir, "roc_pr.png")
    metrics_thresh_path = os.path.join(plots_dir, "metrics_threshold.png")
    cm_path = os.path.join(plots_dir, "confusion_matrix.png")
    cal_path = os.path.join(plots_dir, "calibration.png")
    pred_dist_path = os.path.join(plots_dir, "prediction_distribution.png")
    metrics_summary_path = os.path.join(plots_dir, "metrics_summary.png")
    decision_curve_path = os.path.join(plots_dir, "decision_curve.png")
    expected_cost_path = os.path.join(plots_dir, "expected_cost.png")
    risk_dist_path = os.path.join(plots_dir, "risk_distribution.png")
    snapshots_path = os.path.join(plots_dir, "threshold_snapshots.png")

    prevalence = df['y_true'].mean()
    youden_thresh = calculate_optimal_threshold(df['y_true'].values, df['y_pred'].values)
    thresholds_labels = [
        (0.5, "Fixed 0.5", "t05"),
        (float(prevalence), "Prevalence", "tprev"),
        (float(youden_thresh), "Youden", "tyouden"),
        (float(manual_threshold) if manual_threshold is not None else float(youden_thresh), "Manual" if manual_threshold is not None else "Manual (not set)", "tmanual"),
    ]
    tbl_paths, cm_paths = generate_threshold_tables_and_cms(df['y_true'].values, df['y_pred'].values, thresholds_labels, color_scheme_enum.value, dpi, plots_dir)

    prevalence_text = f"Prevalence in uploaded data: {prevalence:.3f} (positives: {int(df['y_true'].sum())}/{len(df)})"
    threshold_text_out = "Using optimal threshold by Youden (ROC)"
    point_summary_path = metrics_summary_path

    return (
        report_path,                 # class_pdf
        metrics_summary_path,        # class_summary
        prevalence_text,             # class_prev
        threshold_text_out,          # class_thresh_used
        roc_pr_path,                 # class_roc
        risk_dist_path,              # class_risk
        metrics_thresh_path,         # class_thresh
        pred_dist_path,              # class_dist
        tbl_paths["Fixed 0.5"],      # class_tbl_05
        tbl_paths["Prevalence"],     # class_tbl_prev
        tbl_paths["Youden"],         # class_tbl_youden
        tbl_paths["Manual" if manual_threshold is not None else "Manual (not set)"],  # class_tbl_manual
        cm_paths["Fixed 0.5"],       # class_cm_05
        cm_paths["Prevalence"],      # class_cm_prev
        cm_paths["Youden"],          # class_cm_youden
        cm_paths["Manual" if manual_threshold is not None else "Manual (not set)"],   # class_cm_manual
        cal_path,                    # class_cal
        decision_curve_path,         # class_decision
        expected_cost_path,          # class_cost
        snapshots_path,              # class_snapshots
        df['y_true'].values,         # state_y_true
        df['y_pred'].values,         # state_y_pred
        color_scheme,                # state_color
        dpi,                         # state_dpi
        plots_dir,                   # state_plots_dir
        point_summary_path,          # class_point_summary
        manual_threshold             # state_manual_thresh
    )


def process_regression_csv(csv_file, n_bootstrap=1000, dpi=72, color_scheme="DEFAULT"):
    """Process regression data"""
    if csv_file is None:
        raise ValueError("No CSV file uploaded. Please upload a file before generating the report.")
    color_scheme_enum = REGRESSION_COLOR_SCHEME_MAP[color_scheme]

    df = pd.read_csv(csv_file.name)

    required_columns = ['y_true', 'y_pred']
    if not all(col in df.columns for col in required_columns):
        raise ValueError("CSV file must contain 'y_true' and 'y_pred' columns")

    clean_results_dir()

    report_path = generate_regression_report(
        y_true=df['y_true'].values,
        y_pred=df['y_pred'].values,
        output_path=os.path.join(RESULTS_DIR, "regression_report.pdf"),
        n_bootstrap=n_bootstrap,
        random_seed=42,
        dpi=dpi,
        color_scheme=color_scheme_enum
    )

    plots_dir = os.path.join(RESULTS_DIR, "plots")
    plot_paths = [
        os.path.join(plots_dir, "scatter_regression.png"),
        os.path.join(plots_dir, "residuals.png"),
        os.path.join(plots_dir, "qq_plot.png"),
        os.path.join(plots_dir, "bland_altman.png"),
        os.path.join(plots_dir, "error_distribution.png"),
        os.path.join(plots_dir, "metrics_summary.png")
    ]

    return report_path, *plot_paths


def process_segmentation_files(gt_file, pred_file, n_bootstrap=500, dpi=72, color_scheme="DEFAULT"):
    """Process segmentation data from numpy files"""
    if gt_file is None or pred_file is None:
        raise ValueError("Both .npy files are required: ground truth and prediction.")
    color_scheme_enum = SEGMENTATION_COLOR_SCHEME_MAP[color_scheme]

    y_true = np.load(gt_file.name)
    y_pred = np.load(pred_file.name)

    clean_results_dir()

    report_path = generate_segmentation_report(
        y_true=y_true,
        y_pred=y_pred,
        output_path=os.path.join(RESULTS_DIR, "segmentation_report.pdf"),
        n_bootstrap=n_bootstrap,
        random_seed=42,
        dpi=dpi,
        color_scheme=color_scheme_enum
    )

    plots_dir = os.path.join(RESULTS_DIR, "plots")
    plot_paths = [
        os.path.join(plots_dir, "segmentation_comparison.png"),
        os.path.join(plots_dir, "confusion_matrix.png"),
        os.path.join(plots_dir, "metrics_bar_chart.png"),
        os.path.join(plots_dir, "surface_distance.png"),
        os.path.join(plots_dir, "metrics_summary.png")
    ]

    return report_path, *plot_paths


def process_detection_json(json_file, n_bootstrap=500, dpi=72, color_scheme="DEFAULT"):
    """Process detection data from JSON file"""
    if json_file is None:
        raise ValueError("No JSON file uploaded. Please upload a file before generating the report.")
    color_scheme_enum = DETECTION_COLOR_SCHEME_MAP[color_scheme]

    with open(json_file.name, 'r') as f:
        data = json.load(f)

    predictions = data.get('predictions', [])
    ground_truths = data.get('ground_truths', [])

    clean_results_dir()

    report_path = generate_detection_report(
        predictions=predictions,
        ground_truths=ground_truths,
        output_path=os.path.join(RESULTS_DIR, "detection_report.pdf"),
        n_bootstrap=n_bootstrap,
        random_seed=42,
        dpi=dpi,
        color_scheme=color_scheme_enum
    )

    plots_dir = os.path.join(RESULTS_DIR, "plots")
    plot_paths = [
        os.path.join(plots_dir, "precision_recall.png"),
        os.path.join(plots_dir, "froc_curve.png"),
        os.path.join(plots_dir, "iou_distribution.png"),
        os.path.join(plots_dir, "confidence_distribution.png"),
        os.path.join(plots_dir, "metrics_summary.png")
    ]

    return report_path, *plot_paths


# Create tabs for different report types
with gr.Blocks(title="Omnibin - ML Metrics Report Generator") as app:
    gr.Markdown("# Omnibin - Comprehensive ML Metrics Report Generator")
    gr.Markdown("Generate detailed evaluation reports for classification, regression, segmentation, and detection tasks.")

    with gr.Tabs():
        # Binary Classification Tab
        with gr.TabItem("Binary Classification"):
            gr.Markdown("### Binary Classification Report")
            gr.Markdown("Upload a CSV with 'y_true' (0/1) and 'y_pred' (0-1 probability) columns.")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Download example file to try:**")
                    gr.File(
                        value=os.path.join(EXAMPLES_DIR, "classification_example.csv"),
                        label="Example: classification_example.csv",
                        interactive=False
                    )
                    gr.Markdown("---")
                    class_csv = gr.File(label="Upload CSV")
                    class_bootstrap = gr.Number(label="Bootstrap Iterations", value=1000, minimum=100, maximum=10000)
                    class_dpi = gr.Number(label="DPI", value=72, minimum=50, maximum=300)
                    class_color = gr.Dropdown(label="Color Scheme", choices=["DEFAULT", "MONOCHROME", "VIBRANT"], value="DEFAULT")
                    class_preserve = gr.Checkbox(label="Preserve prevalence in bootstrap", value=True)
                    class_btn = gr.Button("Generate Report", variant="primary")

                with gr.Column():
                    class_pdf = gr.File(label="Report PDF")
                    class_summary = gr.Image(label="Metrics Summary")
                    class_prev = gr.Markdown()
                    class_thresh_used = gr.Markdown()
                    class_point_summary = gr.Image(label="Threshold-adjusted Metrics (no CI)")
                    with gr.Row():
                        class_thresh_slider = gr.Slider(label="Adjust Threshold", minimum=0, maximum=1, step=0.01, value=0.5)
                        class_thresh_text = gr.Textbox(label="Threshold (manual, optional)", placeholder="e.g., 0.1")
                        class_thresh_btn = gr.Button("Apply Threshold")
                    with gr.Tabs():
                        with gr.TabItem("Discrimination"):
                            class_roc = gr.Image(label="ROC/PR Curves")
                            class_dist = gr.Image(label="Distribution of Predictions")
                        with gr.TabItem("Threshold analysis"):
                            class_thresh = gr.Image(label="Metrics vs Threshold")
                            class_tbl_05 = gr.Image(label="Table (t=0.5)")
                            class_tbl_prev = gr.Image(label="Table (Prevalence)")
                            class_tbl_youden = gr.Image(label="Table (Youden)")
                            class_tbl_manual = gr.Image(label="Table (Manual)")
                            class_cm_05 = gr.Image(label="CM (t=0.5)")
                            class_cm_prev = gr.Image(label="CM (Prevalence)")
                            class_cm_youden = gr.Image(label="CM (Youden)")
                            class_cm_manual = gr.Image(label="CM (Manual)")
                            class_snapshots = gr.Image(label="Threshold Snapshots (0.5 / prevalence / Youden / manual)")
                        with gr.TabItem("Calibration"):
                            class_cal = gr.Image(label="Calibration")
                            class_risk = gr.Image(label="Risk Distribution (violin)")
                        with gr.TabItem("Overall performance"):
                            class_overall_placeholder = gr.Markdown("Included in Metrics Summary")
                        with gr.TabItem("Clinical utility"):
                            class_decision = gr.Image(label="Decision Curve")
                            class_cost = gr.Image(label="Expected Cost")

            # States to reuse data without re-uploading / re-bootstrap
            state_y_true = gr.State()
            state_y_pred = gr.State()
            state_color = gr.State()
            state_dpi = gr.State()
            state_plots_dir = gr.State()
            state_manual_thresh = gr.State(value=None)

            class_btn.click(
                process_classification_csv,
                inputs=[class_csv, class_bootstrap, class_dpi, class_color, class_preserve, state_manual_thresh],
                outputs=[
                    class_pdf, class_summary, class_prev, class_thresh_used,
                    class_roc, class_risk, class_thresh, class_dist,
                    class_tbl_05, class_tbl_prev, class_tbl_youden, class_tbl_manual,
                    class_cm_05, class_cm_prev, class_cm_youden, class_cm_manual,
                    class_cal, class_decision, class_cost, class_snapshots,
                    state_y_true, state_y_pred, state_color, state_dpi, state_plots_dir,
                    class_point_summary, state_manual_thresh
                ]
            )

            class_thresh_btn.click(
                update_classification_threshold,
                inputs=[state_y_true, state_y_pred, state_color, state_dpi, state_plots_dir, class_thresh_slider, class_thresh_text],
                outputs=[class_point_summary, class_cm_manual, class_tbl_manual, class_snapshots, class_thresh_used, state_manual_thresh]
            )

        # Regression Tab
        with gr.TabItem("Regression"):
            gr.Markdown("### Regression Report")
            gr.Markdown("Upload a CSV with 'y_true' and 'y_pred' columns (continuous values).")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Download example file to try:**")
                    gr.File(
                        value=os.path.join(EXAMPLES_DIR, "regression_example.csv"),
                        label="Example: regression_example.csv",
                        interactive=False
                    )
                    gr.Markdown("---")
                    reg_csv = gr.File(label="Upload CSV")
                    reg_bootstrap = gr.Number(label="Bootstrap Iterations", value=1000, minimum=100, maximum=10000)
                    reg_dpi = gr.Number(label="DPI", value=72, minimum=50, maximum=300)
                    reg_color = gr.Dropdown(label="Color Scheme", choices=["DEFAULT", "MONOCHROME", "VIBRANT"], value="DEFAULT")
                    reg_btn = gr.Button("Generate Report", variant="primary")

                with gr.Column():
                    reg_pdf = gr.File(label="Report PDF")
                    reg_scatter = gr.Image(label="Scatter Plot")
                    reg_residuals = gr.Image(label="Residuals")
                    reg_qq = gr.Image(label="Q-Q Plot")
                    reg_bland = gr.Image(label="Bland-Altman")
                    reg_error = gr.Image(label="Error Distribution")
                    reg_summary = gr.Image(label="Metrics Summary")

            reg_btn.click(
                process_regression_csv,
                inputs=[reg_csv, reg_bootstrap, reg_dpi, reg_color],
                outputs=[reg_pdf, reg_scatter, reg_residuals, reg_qq, reg_bland, reg_error, reg_summary]
            )

        # Segmentation Tab
        with gr.TabItem("Segmentation"):
            gr.Markdown("### Segmentation Report")
            gr.Markdown("Upload two NumPy (.npy) files: ground truth mask and prediction mask.")

            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Download example files to try:**")
                    with gr.Row():
                        gr.File(
                            value=os.path.join(EXAMPLES_DIR, "segmentation_2d_ground_truth.npy"),
                            label="Example: Ground Truth (2D)",
                            interactive=False
                        )
                        gr.File(
                            value=os.path.join(EXAMPLES_DIR, "segmentation_2d_prediction.npy"),
                            label="Example: Prediction (2D)",
                            interactive=False
                        )
                    gr.Markdown("---")
                    seg_gt = gr.File(label="Ground Truth Mask (.npy)")
                    seg_pred = gr.File(label="Prediction Mask (.npy)")
                    seg_bootstrap = gr.Number(label="Bootstrap Iterations", value=500, minimum=50, maximum=5000)
                    seg_dpi = gr.Number(label="DPI", value=72, minimum=50, maximum=300)
                    seg_color = gr.Dropdown(label="Color Scheme", choices=["DEFAULT", "MONOCHROME", "VIBRANT"], value="DEFAULT")
                    seg_btn = gr.Button("Generate Report", variant="primary")

                with gr.Column():
                    seg_pdf = gr.File(label="Report PDF")
                    seg_compare = gr.Image(label="Segmentation Comparison")
                    seg_cm = gr.Image(label="Confusion Matrix")
                    seg_bar = gr.Image(label="Metrics Bar Chart")
                    seg_surface = gr.Image(label="Surface Distance")
                    seg_summary = gr.Image(label="Metrics Summary")

            seg_btn.click(
                process_segmentation_files,
                inputs=[seg_gt, seg_pred, seg_bootstrap, seg_dpi, seg_color],
                outputs=[seg_pdf, seg_compare, seg_cm, seg_bar, seg_surface, seg_summary]
            )

        # Detection Tab
        with gr.TabItem("Detection"):
            gr.Markdown("### Object Detection Report")
            gr.Markdown("""
            Upload a JSON file with the following structure:
            ```json
            {
                "predictions": [
                    [{"box": [x1,y1,x2,y2], "score": 0.9}, ...],
                    ...
                ],
                "ground_truths": [
                    [[x1,y1,x2,y2], ...],
                    ...
                ]
            }
            ```
            """)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Download example file to try:**")
                    gr.File(
                        value=os.path.join(EXAMPLES_DIR, "detection_example.json"),
                        label="Example: detection_example.json",
                        interactive=False
                    )
                    gr.Markdown("---")
                    det_json = gr.File(label="Upload JSON")
                    det_bootstrap = gr.Number(label="Bootstrap Iterations", value=500, minimum=50, maximum=5000)
                    det_dpi = gr.Number(label="DPI", value=72, minimum=50, maximum=300)
                    det_color = gr.Dropdown(label="Color Scheme", choices=["DEFAULT", "MONOCHROME", "VIBRANT"], value="DEFAULT")
                    det_btn = gr.Button("Generate Report", variant="primary")

                with gr.Column():
                    det_pdf = gr.File(label="Report PDF")
                    det_pr = gr.Image(label="Precision-Recall Curve")
                    det_froc = gr.Image(label="FROC Curve")
                    det_iou = gr.Image(label="IoU Distribution")
                    det_conf = gr.Image(label="Confidence Distribution")
                    det_summary = gr.Image(label="Metrics Summary")

            det_btn.click(
                process_detection_json,
                inputs=[det_json, det_bootstrap, det_dpi, det_color],
                outputs=[det_pdf, det_pr, det_froc, det_iou, det_conf, det_summary]
            )


if __name__ == "__main__":
    app.launch()
