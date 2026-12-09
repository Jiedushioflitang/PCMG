"""Metrics computed independently from a single, identified prediction set."""
from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score, roc_auc_score, roc_curve


def _validate_predictions(y_true, probabilities) -> tuple[np.ndarray, np.ndarray]:
    """Shared strict contract for multiclass probability-based metrics.

    Labels are validated before conversion, so fractional labels cannot be
    silently truncated. Probability matrices must contain real numeric values;
    numeric strings, complex values and object arrays are not accepted.
    """
    y = np.asarray(y_true)
    p = np.asarray(probabilities)
    if y.ndim != 1 or p.ndim != 2 or len(y) != len(p) or not len(y) or p.shape[1] < 2:
        raise ValueError("Expected nonempty labels [N] and probabilities [N,K], K >= 2")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Labels must be integer class indices")
    if not (np.issubdtype(p.dtype, np.integer) or np.issubdtype(p.dtype, np.floating)):
        raise ValueError("Probabilities must be a real numeric matrix")
    p = p.astype(np.float64, copy=False)
    k = p.shape[1]
    if np.any(y < 0) or np.any(y >= k):
        raise ValueError("Labels must be in [0, K)")
    if not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1):
        raise ValueError("Scores must be finite probabilities on [0,1]")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("Rows of multiclass probabilities must sum to one")
    return y.astype(np.int64, copy=False), p


def classification_metrics(y_true, probabilities, *, identity_eer: bool = False) -> dict[str, Any]:
    """Use fixed-label macro averaging; absent classes yield None, never a proxy.

    identity_eer is explicitly a pooled one-vs-rest *classification-score*
    protocol. It is not a biometric template/pair verification experiment.
    """
    y, p = _validate_predictions(y_true, probabilities)
    k = p.shape[1]
    prediction = p.argmax(axis=1)
    cm = confusion_matrix(y, prediction, labels=np.arange(k)).astype(np.int64)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)
    predicted_support = cm.sum(axis=0)
    fn, fp = support - tp, predicted_support - tp
    tn = len(y) - tp - fn - fp
    all_present = bool(np.all(support > 0))
    recall = np.divide(tp, support, out=np.full(k, np.nan), where=support > 0)
    f1_den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, f1_den, out=np.zeros(k), where=f1_den > 0)
    spec_den = tn + fp
    specificity = np.divide(tn, spec_den, out=np.full(k, np.nan), where=spec_den > 0)
    reasons: dict[str, str] = {}
    if not all_present:
        reasons["balanced_accuracy"] = "At least one configured class has no true test samples"
        reasons["macro_f1"] = "Fixed-label macro comparison requires all configured classes"
    auc = []
    for c in range(k):
        binary = (y == c).astype(np.int8)
        auc.append(float(roc_auc_score(binary, p[:, c])) if 0 < binary.sum() < len(y) else None)
    macro_auc = float(np.mean(auc)) if all(a is not None for a in auc) else None
    if macro_auc is None:
        reasons["macro_ovr_auc"] = "At least one one-vs-rest ROC lacks positives or negatives"
    # A degenerate constant prediction/target pair has undefined kappa.
    observed = float(tp.sum() / len(y))
    chance = float(np.dot(support / len(y), predicted_support / len(y)))
    kappa = float(cohen_kappa_score(y, prediction, labels=np.arange(k))) if chance < 1 - 1e-14 else None
    if kappa is None:
        reasons["kappa"] = "Expected agreement equals one"
    out: dict[str, Any] = {
        "n_samples": int(len(y)), "n_classes": int(k),
        "accuracy": observed,
        "balanced_accuracy": float(recall.mean()) if all_present else None,
        "macro_f1": float(f1.mean()) if all_present else None,
        "kappa": kappa,
        "macro_ovr_auc": macro_auc,
        "macro_specificity": float(specificity.mean()) if np.all(np.isfinite(specificity)) else None,
        "class_support": support.tolist(), "predicted_support": predicted_support.tolist(),
        "confusion_matrix": cm.tolist(),
        "per_class": {"recall": [float(v) if np.isfinite(v) else None for v in recall],
                      "f1": f1.tolist(), "specificity": [float(v) if np.isfinite(v) else None for v in specificity],
                      "ovr_auc": auc},
        "undefined_reasons": reasons,
        "averaging": "fixed configured labels, unweighted macro; fraction units",
    }
    if identity_eer:
        out["classification_ovr_eer"] = classification_ovr_eer(y, p)
    return out


def classification_ovr_eer(y_true, probabilities) -> dict[str, Any]:
    """Flatten N x K claim scores: N genuine, N(K-1) impostor claims.

    Higher p[i,c] means more evidence that sample i belongs to identity c.
    EER is obtained by linear interpolation of the empirical ROC/FNR crossing.
    """
    y, p = _validate_predictions(y_true, probabilities)
    genuine = (y[:, None] == np.arange(p.shape[1])[None, :]).ravel().astype(np.int8)
    fpr, tpr, thresholds = roc_curve(genuine, p.ravel(), drop_intermediate=False)
    fnr = 1 - tpr
    delta = fpr - fnr
    right = int(np.flatnonzero(delta >= 0)[0])
    if right == 0:
        rate, threshold = float(fpr[0]), float(thresholds[0])
    else:
        left = right - 1
        alpha = float(-delta[left] / (delta[right] - delta[left])) if delta[right] != delta[left] else 0.0
        rate = float(fpr[left] + alpha * (fpr[right] - fpr[left]))
        endpoints = thresholds[[left, right]]
        threshold = float(endpoints[0] + alpha * (endpoints[1] - endpoints[0])) if np.all(np.isfinite(endpoints)) else None
    return {"rate": rate, "threshold": threshold,
            "protocol": "pooled classification-softmax one-vs-rest claims; not template verification",
            "genuine_claims": int(genuine.sum()), "impostor_claims": int(len(genuine) - genuine.sum()),
            "interpolation": "linear ROC/FNR crossing"}
