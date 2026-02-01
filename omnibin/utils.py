import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_curve,
    precision_recall_curve,
    auc,
    log_loss,
    balanced_accuracy_score,
    cohen_kappa_score,
    brier_score_loss
)
from sklearn.calibration import calibration_curve
from enum import Enum
import os

class ColorScheme(Enum):
    DEFAULT = {
        'positive_class': 'tab:blue',
        'negative_class': 'tab:orange',
        'roc_curve': 'tab:blue',
        'pr_curve': 'tab:blue',
        'threshold_line': 'black',
        'calibration_curve': 'tab:blue',
        'calibration_reference': 'gray',
        'metrics_colors': ['tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange', 'tab:brown', 'tab:pink'],
        'cmap': 'Blues'
    }
    
    MONOCHROME = {
        'positive_class': '#404040',
        'negative_class': '#808080',
        'roc_curve': '#000000',
        'pr_curve': '#000000',
        'threshold_line': '#000000',
        'calibration_curve': '#000000',
        'calibration_reference': '#808080',
        'metrics_colors': ['#000000', '#404040', '#606060', '#808080', '#A0A0A0', '#C0C0C0', '#E0E0E0'],
        'cmap': 'Greys'
    }
    
    VIBRANT = {
        'positive_class': '#FF6B6B',
        'negative_class': '#4ECDC4',
        'roc_curve': '#FF6B6B',
        'pr_curve': '#4ECDC4',
        'threshold_line': '#2C3E50',
        'calibration_curve': '#FF6B6B',
        'calibration_reference': '#95A5A6',
        'metrics_colors': ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEEAD', '#D4A5A5', '#9B59B6'],
        'cmap': 'Greens'
    }

def calculate_metrics_by_threshold(y_true, y_scores):
    """Calculate various metrics across different thresholds."""
    thresholds = np.linspace(0, 1, 100)
    metrics_by_threshold = []

    for t in tqdm(thresholds, desc="Calculating metrics across thresholds"):
        y_pred = (y_scores >= t).astype(int)
        acc = accuracy_score(y_true, y_pred)
        sens = recall_score(y_true, y_pred)
        spec = recall_score(y_true, y_pred, pos_label=0)
        ppv = precision_score(y_true, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        metrics_by_threshold.append([t, acc, sens, spec, ppv, mcc, f1])

    return pd.DataFrame(metrics_by_threshold, columns=[
        "Threshold", "Accuracy", "Sensitivity", "Specificity",
        "PPV", "MCC", "F1 Score"
    ])

def _stratified_indices(y_true):
    """Return a bootstrap index array that preserves prevalence."""
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        # fallback to ordinary bootstrap if one class is missing
        return np.random.choice(range(len(y_true)), len(y_true), replace=True)
    boot_pos = np.random.choice(pos_idx, len(pos_idx), replace=True)
    boot_neg = np.random.choice(neg_idx, len(neg_idx), replace=True)
    indices = np.concatenate([boot_pos, boot_neg])
    np.random.shuffle(indices)
    return indices


def bootstrap_metric(metric_func, y_true, y_scores, n_boot=1000, preserve_prevalence=True):
    """Calculate bootstrap confidence intervals for a given metric."""
    stats = []
    for _ in tqdm(range(n_boot), desc="Bootstrap iterations", leave=False):
        if preserve_prevalence:
            indices = _stratified_indices(y_true)
        else:
            indices = np.random.choice(range(len(y_true)), len(y_true), replace=True)
        try:
            stats.append(metric_func(y_true[indices], y_scores[indices]))
        except:
            continue
    return np.percentile(stats, [2.5, 97.5])


def bootstrap_metrics_multi(metric_functions, y_true, y_scores, n_boot=1000, preserve_prevalence=True):
    """
    Calculate bootstrap confidence intervals for multiple metrics in one pass.

    Parameters
    ----------
    metric_functions : dict[str, callable]
        Mapping from metric name to a function (yt, ys) -> scalar.
    y_true : array-like
    y_scores : array-like
    n_boot : int
    preserve_prevalence : bool

    Returns
    -------
    dict[str, tuple]
        Dict of metric -> (lower, upper) percentile CI.
    """
    collected = {name: [] for name in metric_functions}
    for _ in tqdm(range(n_boot), desc="Bootstrap iterations (multi-metric)", leave=False):
        if preserve_prevalence:
            indices = _stratified_indices(y_true)
        else:
            indices = np.random.choice(range(len(y_true)), len(y_true), replace=True)
        yt = y_true[indices]
        ys = y_scores[indices]
        for name, func in metric_functions.items():
            try:
                collected[name].append(func(yt, ys))
            except Exception:
                collected[name].append(np.nan)
    return {
        name: np.nanpercentile(vals, [2.5, 97.5])
        for name, vals in collected.items()
    }

def bootstrap_curves(y_true, y_scores, n_boot=1000, preserve_prevalence=True):
    """Calculate bootstrap confidence intervals for ROC and PR curves."""
    tprs = []
    fprs = []
    precisions = []
    recalls = []
    
    base_fpr, base_tpr, _ = roc_curve(y_true, y_scores)
    base_precision, base_recall, _ = precision_recall_curve(y_true, y_scores)
    
    common_fpr = np.linspace(0, 1, 100)
    common_recall = np.linspace(0, 1, 100)
    
    for _ in tqdm(range(n_boot), desc="Bootstrap iterations for curves", leave=False):
        if preserve_prevalence:
            indices = _stratified_indices(y_true)
        else:
            indices = np.random.choice(range(len(y_true)), len(y_true), replace=True)
        try:
            fpr, tpr, _ = roc_curve(y_true[indices], y_scores[indices])
            tpr_interp = np.interp(common_fpr, fpr, tpr)
            tprs.append(tpr_interp)
            
            precision, recall, _ = precision_recall_curve(y_true[indices], y_scores[indices])
            sort_idx = np.argsort(recall)
            recall = recall[sort_idx]
            precision = precision[sort_idx]
            precision_interp = np.interp(common_recall, recall, precision)
            precisions.append(precision_interp)
        except:
            continue
    
    tpr_ci = np.percentile(tprs, [2.5, 97.5], axis=0)
    precision_ci = np.percentile(precisions, [2.5, 97.5], axis=0)
    
    return tpr_ci, precision_ci, common_fpr, common_recall

def calculate_optimal_threshold(y_true, y_scores):
    """Calculate the optimal threshold using ROC curve."""
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
    j_scores = tpr - fpr
    return roc_thresholds[np.argmax(j_scores)]

def _partial_auc(y_true, y_scores, min_sensitivity=0.8):
    """Partial AUROC for sensitivities >= min_sensitivity with re-baseline."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    mask = tpr >= min_sensitivity
    if mask.sum() < 2:
        return np.nan
    idx = np.where(mask)[0]
    start, end = idx[0], idx[-1] + 1
    tpr_adj = tpr[start:end] - min_sensitivity
    return auc(fpr[start:end], tpr_adj)


def _ece(y_true, y_scores, n_bins=10):
    """Expected Calibration Error with equal-width bins."""
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(y_scores, bins) - 1
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            acc = y_true[mask].mean()
            conf = y_scores[mask].mean()
            ece += np.abs(acc - conf) * mask.mean()
    return ece


def _ici(y_true, y_scores):
    """Integrated Calibration Index: mean absolute calibration error."""
    return np.mean(np.abs(y_true - y_scores))


def _eci(y_true, y_scores):
    """Estimated Calibration Index: root mean square calibration error."""
    return np.sqrt(np.mean((y_true - y_scores) ** 2))


def _loglikelihood(y_true, y_scores):
    eps = 1e-15
    y_scores = np.clip(y_scores, eps, 1 - eps)
    return np.sum(y_true * np.log(y_scores) + (1 - y_true) * np.log(1 - y_scores))

def _safe_log_loss(y_true, y_scores):
    try:
        return log_loss(y_true, y_scores, labels=[0, 1], normalize=False)
    except ValueError:
        return np.nan


def _scaled_brier(y_true, y_scores):
    """Brier Skill Score / Index of Prediction Accuracy."""
    bs = brier_score_loss(y_true, y_scores)
    bs_null = brier_score_loss(y_true, np.repeat(y_true.mean(), len(y_true)))
    if bs_null == 0:
        return np.nan
    return 1 - bs / bs_null


def _r2_cox_snell(y_true, y_scores):
    n = len(y_true)
    ll_full = _loglikelihood(y_true, y_scores)
    ll_null = _loglikelihood(y_true, np.repeat(y_true.mean(), n))
    return 1 - np.exp((ll_null - ll_full) * 2 / n)


def _r2_nagelkerke(y_true, y_scores):
    n = len(y_true)
    r2_cs = _r2_cox_snell(y_true, y_scores)
    ll_null = _loglikelihood(y_true, np.repeat(y_true.mean(), n))
    return r2_cs / (1 - np.exp(2 * ll_null / n))


def _r2_mcfadden(y_true, y_scores):
    ll_full = _loglikelihood(y_true, y_scores)
    ll_null = _loglikelihood(y_true, np.repeat(y_true.mean(), len(y_true)))
    return 1 - ll_full / ll_null


def _diagnostic_odds_ratio(tp, fp, fn, tn):
    if fp == 0 or fn == 0:
        return np.inf
    return (tp / fn) / (fp / tn)

def _lr_positive(sensitivity, specificity):
    denom = 1 - specificity
    return np.inf if denom == 0 else sensitivity / denom


def _lr_negative(sensitivity, specificity):
    if specificity == 0:
        return np.inf
    return (1 - sensitivity) / specificity


def _net_benefit(tp, fp, n, threshold):
    if threshold in (0, 1):
        return np.nan
    return (tp / n) - (fp / n) * (threshold / (1 - threshold))


def _expected_cost(tp, fp, fn, tn, cost_fp=1.0, cost_fn=1.0):
    return fp * cost_fp + fn * cost_fn


def plot_decision_curve(y_true, y_scores, colors, dpi, plots_dir, thresholds=None):
    """Plot decision curve (net benefit across thresholds)."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.6, 60)
    n = len(y_true)
    prevalence = y_true.mean()
    nb_model = []
    nb_all = []
    nb_none = np.zeros_like(thresholds)
    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        nb_model.append(_net_benefit(tp, fp, n, t))
        # treat-all net benefit
        nb_all.append(prevalence - (1 - prevalence) * (t / (1 - t)))
    plt.figure(figsize=(8, 6), dpi=dpi)
    plt.plot(thresholds, nb_model, label="Model", color=colors['roc_curve'])
    plt.plot(thresholds, nb_all, label="Treat All", color="gray", linestyle="--")
    plt.plot(thresholds, nb_none, label="Treat None", color="black", linestyle=":")
    plt.xlabel("Decision Threshold")
    plt.ylabel("Net Benefit")
    plt.title("Decision Curve")
    plt.legend()
    plt.savefig(os.path.join(plots_dir, "decision_curve.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()


def plot_expected_cost_curve(y_true, y_scores, colors, dpi, plots_dir, thresholds=None, cost_fp=1.0, cost_fn=1.0):
    """Plot expected cost across thresholds."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.6, 60)
    costs = []
    n = len(y_true)
    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        tp = ((y_true == 1) & (y_pred == 1)).sum()
        fp = ((y_true == 0) & (y_pred == 1)).sum()
        tn = ((y_true == 0) & (y_pred == 0)).sum()
        fn = ((y_true == 1) & (y_pred == 0)).sum()
        costs.append(_expected_cost(tp, fp, fn, tn, cost_fp=cost_fp, cost_fn=cost_fn) / n)
    plt.figure(figsize=(8, 6), dpi=dpi)
    plt.plot(thresholds, costs, label="Model", color=colors['pr_curve'])
    plt.xlabel("Decision Threshold")
    plt.ylabel("Expected Cost (per sample)")
    plt.title("Expected Cost Curve")
    plt.legend()
    plt.savefig(os.path.join(plots_dir, "expected_cost.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()


def plot_risk_distribution(y_true, y_scores, colors, dpi, plots_dir):
    """Plot predicted probability distribution by class."""
    plt.figure(figsize=(8, 6), dpi=dpi)
    data = pd.DataFrame({"prob": y_scores, "label": y_true})
    sns.violinplot(x="label", y="prob", hue="label", data=data, palette=[colors['negative_class'], colors['positive_class']], cut=0, legend=False)
    sns.boxplot(x="label", y="prob", data=data, width=0.2, showcaps=True, boxprops={'facecolor':'none'}, showfliers=False, whiskerprops={'linewidth':1}, color="black")
    plt.xticks([0, 1], ["Negative", "Positive"])
    plt.xlabel("True Class")
    plt.ylabel("Predicted Probability")
    plt.title("Risk Distribution by True Class")
    plt.legend([], [], frameon=False)
    plt.savefig(os.path.join(plots_dir, "risk_distribution.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()

def plot_info_page(prevalence, threshold, criterion, dpi, plots_dir):
    """Create a simple info page with prevalence and threshold details."""
    plt.figure(figsize=(8.5, 11), dpi=dpi)
    plt.axis("off")
    txt = (
        f"Binary Classification Report\n\n"
        f"Threshold used: {threshold:.3f}\n"
        f"Threshold criterion: {criterion}\n\n"
        f"Prevalence (positives/total): {prevalence:.3f}"
    )
    plt.text(0.05, 0.9, txt, fontsize=14, va="top")
    plt.savefig(os.path.join(plots_dir, "info.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()


def calculate_metrics_summary(
    y_true,
    y_scores,
    best_thresh,
    min_sensitivity_paauc=0.8,
    cost_fp=1.0,
    cost_fn=1.0,
    criterion_label="optimal ROC Youden",
):
    """Calculate summary metrics (full set) at the chosen threshold."""
    y_pred_opt = (y_scores >= best_thresh).astype(int)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_scores)
    auc_pr = auc(recall_curve, precision_curve)
    ap = average_precision_score(y_true, y_scores)
    p_auc = _partial_auc(y_true, y_scores, min_sensitivity=min_sensitivity_paauc)

    tp = ((y_true == 1) & (y_pred_opt == 1)).sum()
    fp = ((y_true == 0) & (y_pred_opt == 1)).sum()
    tn = ((y_true == 0) & (y_pred_opt == 0)).sum()
    fn = ((y_true == 1) & (y_pred_opt == 0)).sum()
    n = len(y_true)

    net_benefit = _net_benefit(tp, fp, n, best_thresh)
    prevalence = y_true.mean()
    std_nb = net_benefit / prevalence if prevalence > 0 else np.nan
    exp_cost = _expected_cost(tp, fp, fn, tn, cost_fp=cost_fp, cost_fn=cost_fn) / n

    # logistic calibration slope/intercept via MLE (better than polyfit)
    eps = 1e-12
    logits = np.log(np.clip(y_scores, eps, 1 - eps) / np.clip(1 - y_scores, eps, 1))[:, None]
    cal_intercept = np.nan
    cal_slope = np.nan
    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(penalty='none', solver='lbfgs', max_iter=1000)
        lr.fit(logits, y_true)
        cal_intercept = lr.intercept_[0]
        cal_slope = lr.coef_[0][0]
    except Exception:
        cal_intercept = np.nan
        cal_slope = np.nan

    return {
        "Accuracy": accuracy_score(y_true, y_pred_opt),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred_opt),
        "Youden Index": recall_score(y_true, y_pred_opt) + recall_score(y_true, y_pred_opt, pos_label=0) - 1,
        "Sensitivity": recall_score(y_true, y_pred_opt),
        "Specificity": recall_score(y_true, y_pred_opt, pos_label=0),
        "LR+": _lr_positive(recall_score(y_true, y_pred_opt), recall_score(y_true, y_pred_opt, pos_label=0)),
        "LR-": _lr_negative(recall_score(y_true, y_pred_opt), recall_score(y_true, y_pred_opt, pos_label=0)),
        "PPV": precision_score(y_true, y_pred_opt, zero_division=0),
        "NPV": precision_score(y_true, y_pred_opt, pos_label=0, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred_opt),
        "F1 Score": f1_score(y_true, y_pred_opt),
        "Cohen Kappa": cohen_kappa_score(y_true, y_pred_opt),
        "Diagnostic Odds Ratio": _diagnostic_odds_ratio(tp, fp, fn, tn),
        "AUC-ROC": roc_auc_score(y_true, y_scores),
        "AUC-PR": auc_pr,
        "Average Precision (AP)": ap,
        "Partial AUC-ROC (sens>=0.8)": p_auc,
        "Log Loss": _safe_log_loss(y_true, y_scores),
        "Log Likelihood": _loglikelihood(y_true, y_scores),
        "Brier Score": brier_score_loss(y_true, y_scores),
        "Scaled Brier / IPA": _scaled_brier(y_true, y_scores),
        "R2 McFadden": _r2_mcfadden(y_true, y_scores),
        "R2 Cox-Snell": _r2_cox_snell(y_true, y_scores),
        "R2 Nagelkerke": _r2_nagelkerke(y_true, y_scores),
        "Discrimination Slope": y_scores[y_true == 1].mean() - y_scores[y_true == 0].mean(),
        "Mean Absolute Prediction Error": np.mean(np.abs(y_true - y_scores)),
        "O:E Ratio": y_true.sum() / max(y_scores.sum(), eps),
        "Calibration Intercept": cal_intercept,
        "Calibration Slope": cal_slope,
        "ECE": _ece(y_true, y_scores),
        "ECI": _eci(y_true, y_scores),
        "ICI": _ici(y_true, y_scores),
        "Net Benefit": net_benefit,
        "Standardized Net Benefit": std_nb,
        "Expected Cost": exp_cost,
        "Prevalence": prevalence,
        "_threshold_info": {
            "threshold": best_thresh,
            "criterion": criterion_label
        }
    }

def calculate_confidence_intervals(y_true, y_scores, best_thresh, n_bootstrap=1000, preserve_prevalence=True):
    """Calculate confidence intervals for all metrics with a single multi-metric bootstrap."""
    metric_functions = {
        "Accuracy": lambda yt, ys: accuracy_score(yt, ys >= best_thresh),
        "Balanced Accuracy": lambda yt, ys: balanced_accuracy_score(yt, ys >= best_thresh),
        "Youden Index": lambda yt, ys: recall_score(yt, ys >= best_thresh) + recall_score(yt, ys >= best_thresh, pos_label=0) - 1,
        "Sensitivity": lambda yt, ys: recall_score(yt, ys >= best_thresh),
        "Specificity": lambda yt, ys: recall_score(yt, ys >= best_thresh, pos_label=0),
        "LR+": lambda yt, ys: _lr_positive(
            recall_score(yt, ys >= best_thresh),
            recall_score(yt, ys >= best_thresh, pos_label=0)
        ),
        "LR-": lambda yt, ys: _lr_negative(
            recall_score(yt, ys >= best_thresh),
            recall_score(yt, ys >= best_thresh, pos_label=0)
        ),
        "PPV": lambda yt, ys: precision_score(yt, ys >= best_thresh, zero_division=0),
        "NPV": lambda yt, ys: precision_score(yt, ys >= best_thresh, pos_label=0, zero_division=0),
        "MCC": lambda yt, ys: matthews_corrcoef(yt, ys >= best_thresh),
        "F1 Score": lambda yt, ys: f1_score(yt, ys >= best_thresh),
        "Cohen Kappa": lambda yt, ys: cohen_kappa_score(yt, ys >= best_thresh),
        "Diagnostic Odds Ratio": lambda yt, ys: _diagnostic_odds_ratio(
            ((yt == 1) & (ys >= best_thresh)).sum(),
            ((yt == 0) & (ys >= best_thresh)).sum(),
            ((yt == 1) & (ys < best_thresh)).sum(),
            ((yt == 0) & (ys < best_thresh)).sum()
        ),
        "AUC-ROC": lambda yt, ys: roc_auc_score(yt, ys),
        "AUC-PR": lambda yt, ys: auc(*precision_recall_curve(yt, ys)[1::-1]),
        "Average Precision (AP)": lambda yt, ys: average_precision_score(yt, ys),
        "Partial AUC-ROC (sens>=0.8)": lambda yt, ys: _partial_auc(yt, ys),
        "Log Loss": lambda yt, ys: _safe_log_loss(yt, ys),
        "Log Likelihood": lambda yt, ys: _loglikelihood(yt, ys),
        "Brier Score": lambda yt, ys: brier_score_loss(yt, ys),
        "Scaled Brier / IPA": lambda yt, ys: _scaled_brier(yt, ys),
        "R2 McFadden": lambda yt, ys: _r2_mcfadden(yt, ys),
        "R2 Cox-Snell": lambda yt, ys: _r2_cox_snell(yt, ys),
        "R2 Nagelkerke": lambda yt, ys: _r2_nagelkerke(yt, ys),
        "Discrimination Slope": lambda yt, ys: ys[yt == 1].mean() - ys[yt == 0].mean(),
        "Mean Absolute Prediction Error": lambda yt, ys: np.mean(np.abs(yt - ys)),
        "O:E Ratio": lambda yt, ys: yt.sum() / max(ys.sum(), 1e-12),
        "Calibration Intercept": lambda yt, ys: np.log(yt.mean() / (1 - yt.mean() + 1e-12)) - np.log(ys.mean() / (1 - ys.mean() + 1e-12)),
        "Calibration Slope": lambda yt, ys: np.polyfit(
            np.log(np.clip(ys, 1e-12, 1 - 1e-12) / np.clip(1 - ys, 1e-12, 1)),
            np.log(np.clip(yt, 1e-12, 1 - 1e-12)) - np.log(np.clip(1 - yt, 1e-12, 1)),
            1
        )[0],
        "ECE": lambda yt, ys: _ece(yt, ys),
        "ECI": lambda yt, ys: _eci(yt, ys),
        "ICI": lambda yt, ys: _ici(yt, ys),
        "Net Benefit": lambda yt, ys: _net_benefit(
            ((yt == 1) & (ys >= best_thresh)).sum(),
            ((yt == 0) & (ys >= best_thresh)).sum(),
            len(yt),
            best_thresh
        ),
        "Standardized Net Benefit": lambda yt, ys: _net_benefit(
            ((yt == 1) & (ys >= best_thresh)).sum(),
            ((yt == 0) & (ys >= best_thresh)).sum(),
            len(yt),
            best_thresh
        ) / yt.mean() if yt.mean() > 0 else np.nan,
        "Expected Cost": lambda yt, ys: _expected_cost(
            ((yt == 1) & (ys >= best_thresh)).sum(),
            ((yt == 0) & (ys >= best_thresh)).sum(),
            ((yt == 1) & (ys < best_thresh)).sum(),
            ((yt == 0) & (ys < best_thresh)).sum()
        ) / len(yt),
        "Prevalence": lambda yt, ys: yt.mean()
    }

    return bootstrap_metrics_multi(metric_functions, y_true, y_scores, n_boot=n_bootstrap, preserve_prevalence=preserve_prevalence)

def create_output_directories(output_path):
    """Create necessary output directories for plots and PDF."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    return plots_dir

def plot_roc_pr_curves(y_true, y_scores, tpr_ci, precision_ci, common_fpr, common_recall, colors, dpi, plots_dir):
    """Generate ROC and PR curves with confidence intervals."""
    plt.figure(figsize=(12, 5), dpi=dpi)
    
    plt.subplot(1, 2, 1)
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    plt.plot(fpr, tpr, label="ROC curve", color=colors['roc_curve'])
    plt.fill_between(common_fpr, tpr_ci[0], tpr_ci[1], alpha=0.3, color=colors['roc_curve'])
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.subplot(1, 2, 2)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    plt.plot(recall, precision, label="PR curve", color=colors['pr_curve'])
    plt.fill_between(common_recall, precision_ci[0], precision_ci[1], alpha=0.3, color=colors['pr_curve'])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    
    plt.savefig(os.path.join(plots_dir, "roc_pr.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()

def plot_metrics_threshold(metrics_df, colors, dpi, plots_dir):
    """Generate metrics vs threshold plot."""
    plt.figure(figsize=(10, 6), dpi=dpi)
    for i, col in enumerate(metrics_df.columns[1:]):
        plt.plot(metrics_df["Threshold"], metrics_df[col], label=col, 
                color=colors['metrics_colors'][i % len(colors['metrics_colors'])])
    plt.xlabel("Threshold")
    plt.ylabel("Metric Value")
    plt.title("Metrics Across Thresholds")
    plt.legend()
    
    plt.savefig(os.path.join(plots_dir, "metrics_threshold.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()

def plot_confusion_matrix(y_true, y_scores, best_thresh, colors, dpi, plots_dir, title=None, filename="confusion_matrix.png"):
    """Generate confusion matrix plot."""
    cm = confusion_matrix(y_true, y_scores >= best_thresh)
    plt.figure(figsize=(5, 4), dpi=dpi)
    sns.heatmap(cm, annot=True, fmt="d", cmap=colors['cmap'], cbar=False, annot_kws={"size": 12})
    ttl = title or "Confusion Matrix"
    plt.title(ttl, fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    
    plt.savefig(os.path.join(plots_dir, filename), dpi=dpi, bbox_inches='tight')
    return plt.gcf()

def plot_calibration(y_true, y_scores, colors, dpi, plots_dir):
    """Generate calibration plot."""
    plt.figure(figsize=(6, 6), dpi=dpi)
    prob_true, prob_pred = calibration_curve(y_true, y_scores, n_bins=10, strategy='uniform')
    plt.plot(prob_pred, prob_true, marker='o', label='Calibration curve', color=colors['calibration_curve'])
    plt.plot([0, 1], [0, 1], linestyle='--', color=colors['calibration_reference'])
    plt.xlabel('Predicted Probability')
    plt.ylabel('True Probability')
    plt.title('Calibration Plot')
    plt.legend()
    
    plt.savefig(os.path.join(plots_dir, "calibration.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()

def plot_metrics_summary(metrics_summary, conf_intervals, dpi, plots_dir):
    """Generate metrics summary table plot split by threshold-free vs threshold-based."""
    threshold_based_keys = [
        "Accuracy", "Balanced Accuracy", "Youden Index", "Sensitivity", "Specificity",
        "LR+", "LR-", "PPV", "NPV", "MCC", "F1 Score", "Cohen Kappa",
        "Diagnostic Odds Ratio", "Net Benefit", "Standardized Net Benefit", "Expected Cost"
    ]
    threshold_free_keys = [k for k in metrics_summary.keys() if k not in threshold_based_keys and k != "_threshold_info"]

    # Build table data
    def _rows(keys):
        return [
            [k, f"{metrics_summary[k]:.3f}", f"[{conf_intervals[k][0]:.3f}, {conf_intervals[k][1]:.3f}]"]
            for k in keys if k in metrics_summary
        ]

    tbl_free = _rows(threshold_free_keys)
    tbl_thresh = _rows(threshold_based_keys)

    fig_rows = len(tbl_free) + len(tbl_thresh) + 4
    fig_height = max(6, 0.3 * fig_rows)
    fig, axes = plt.subplots(2, 1, figsize=(11, fig_height), dpi=dpi)

    # Threshold-free
    axes[0].axis("off")
    axes[0].set_title("Threshold-free metrics", fontweight="bold")
    if tbl_free:
        t1 = axes[0].table(cellText=tbl_free, colLabels=["Metric", "Value", "95% CI"], loc="center")
        t1.auto_set_font_size(False); t1.set_fontsize(8); t1.scale(1.05, 1.05)

    # Threshold-based
    axes[1].axis("off")
    th_info = metrics_summary.get("_threshold_info", {})
    subtitle = f"Threshold-based metrics (threshold={th_info.get('threshold','N/A'):.3f}, criterion={th_info.get('criterion','optimal ROC Youden')})"
    axes[1].set_title(subtitle, fontweight="bold")
    if tbl_thresh:
        t2 = axes[1].table(cellText=tbl_thresh, colLabels=["Metric", "Value", "95% CI"], loc="center")
        t2.auto_set_font_size(False); t2.set_fontsize(8); t2.scale(1.05, 1.05)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "metrics_summary.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf()


def plot_metrics_summary_points(metrics_summary, dpi, plots_dir, filename="metrics_summary_points.png"):
    """Generate metrics summary table with point estimates only."""
    keys = [k for k in metrics_summary.keys() if k != "_threshold_info"]
    table_data = [
        [k, f"{metrics_summary[k]:.3f}"]
        for k in keys
    ]
    fig_height = max(6, 0.25 * len(table_data))
    fig, ax = plt.subplots(figsize=(10, fig_height), dpi=dpi)
    ax.axis("off")
    table = ax.table(cellText=table_data, colLabels=["Metric", "Value"], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.05, 1.05)
    th_info = metrics_summary.get("_threshold_info", {})
    subtitle = f"Point metrics (threshold={th_info.get('threshold','N/A'):.3f}, criterion={th_info.get('criterion','user-selected')})"
    ax.set_title(subtitle, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(plots_dir, filename)
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    return plt.gcf(), out_path

def plot_prediction_distribution(y_true, y_scores, best_thresh, colors, dpi, plots_dir, criterion_label="Optimal (Youden)"):
    """Generate prediction distribution histogram."""
    plt.figure(figsize=(10, 6), dpi=dpi)
    plt.hist(y_scores[y_true == 1], bins=50, alpha=0.5, label='Positive Class', color=colors['positive_class'])
    plt.hist(y_scores[y_true == 0], bins=50, alpha=0.5, label='Negative Class', color=colors['negative_class'])
    plt.axvline(x=best_thresh, color=colors['threshold_line'], linestyle='--', 
                label=f'{criterion_label} ({best_thresh:.3f})')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Count')
    plt.title('Distribution of Predictions')
    plt.legend()
    
    plt.savefig(os.path.join(plots_dir, "prediction_distribution.png"), dpi=dpi, bbox_inches='tight')
    return plt.gcf() 


def plot_threshold_snapshots(y_true, y_scores, thresholds_labels, colors, dpi, plots_dir):
    """Plot multiple threshold views (distribution) in a 2x2 grid."""
    plt.figure(figsize=(12, 10), dpi=dpi)
    for idx, (thresh, label) in enumerate(thresholds_labels):
        ax = plt.subplot(2, 2, idx + 1)
        ax.hist(y_scores[y_true == 1], bins=40, alpha=0.5, label='Positive', color=colors['positive_class'])
        ax.hist(y_scores[y_true == 0], bins=40, alpha=0.5, label='Negative', color=colors['negative_class'])
        ax.axvline(x=thresh, color=colors['threshold_line'], linestyle='--', linewidth=1.5)
        ax.set_title(f"{label} (t={thresh:.3f})")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Count")
        if idx == 0:
            ax.legend()
    plt.tight_layout()
    out_path = os.path.join(plots_dir, "threshold_snapshots.png")
    plt.savefig(out_path, dpi=dpi, bbox_inches='tight')
    return plt.gcf(), out_path


def generate_threshold_tables_and_cms(y_true, y_scores, thresholds_labels, colors, dpi, plots_dir):
    """Create confusion matrices and point-metric tables for multiple thresholds."""
    table_paths = {}
    cm_paths = {}
    for thresh, label, fname_stub in thresholds_labels:
        ms = calculate_metrics_summary(y_true, y_scores, thresh, criterion_label=label)
        _, tbl_path = plot_metrics_summary_points(ms, dpi, plots_dir, filename=f"metrics_summary_points_{fname_stub}.png")
        plot_confusion_matrix(
            y_true, y_scores, thresh, colors, dpi, plots_dir,
            title=f"Confusion Matrix ({label})", filename=f"confusion_matrix_{fname_stub}.png"
        )
        table_paths[label] = tbl_path
        cm_paths[label] = os.path.join(plots_dir, f"confusion_matrix_{fname_stub}.png")
    return table_paths, cm_paths
