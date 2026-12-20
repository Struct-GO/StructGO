"""CAFA-style evaluation metrics with exact IA weighting and GO-DAG propagation."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

from src.data.go_hierarchy import GOHierarchy


def compute_exact_ia_weights(
    obo_path: str,
    train_ann: Dict[str, set],
    vocabs: Dict[str, List[str]],
) -> Tuple[GOHierarchy, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute train-only Information Accretion (IA) and IC: -log2(P(v | parents(v)))."""
    hier = GOHierarchy(obo_path)
    term_to_prots: Dict[str, set] = {}
    n_train = max(len(train_ann), 1)

    for pi, (_, terms) in enumerate(train_ann.items()):
        seen = set()
        for t in terms:
            seen.add(t)
            for a in hier.get_ancestors(t):
                seen.add(a)
        for t in seen:
            term_to_prots.setdefault(t, set()).add(pi)

    ia_by_ont: Dict[str, np.ndarray] = {}
    ic_by_ont: Dict[str, np.ndarray] = {}
    for ont, vocab in vocabs.items():
        ia = np.zeros(len(vocab), dtype=np.float64)
        ic = np.zeros(len(vocab), dtype=np.float64)
        for i, term in enumerate(vocab):
            t_set = term_to_prots.get(term, set())
            c_t = len(t_set)
            ic[i] = -math.log2(max(c_t, 1) / n_train)
            parents = hier.child_to_parents.get(term, [])
            if not parents:
                ia[i] = -math.log2(max(c_t, 1) / n_train)
            else:
                p_sets = [term_to_prots.get(p, set()) for p in parents]
                inter = p_sets[0].copy()
                for s in p_sets[1:]:
                    inter &= s
                c_p = len(inter)
                if c_p <= 0 or c_t <= 0:
                    ia[i] = 0.0
                else:
                    ia[i] = max(0.0, -math.log2(min(c_t / c_p, 1.0)))
        ia_by_ont[ont] = ia
        ic_by_ont[ont] = ic
    return hier, ia_by_ont, ic_by_ont


def propagate_scores_max(probs: np.ndarray, anc_matrix: np.ndarray) -> np.ndarray:
    """Enforce true-path consistency: parent score >= max(descendant scores).

    anc_matrix[child, parent] = 1 with zeros allowed on the diagonal.
    """
    out = probs.copy().astype(np.float32)
    for j in range(out.shape[1]):
        children = np.where(anc_matrix[:, j] > 0.5)[0]
        if len(children) > 0:
            out[:, j] = np.maximum(out[:, j], probs[:, children].max(axis=1))
    return out


def true_path_violation_rate(
    probs: np.ndarray,
    anc_matrix: np.ndarray,
    eps: float = 0.01,
) -> float:
    """Percentage of (protein, child, parent) pairs where p(child) > p(parent) + eps."""
    cs, ps = np.where((anc_matrix > 0.5) & (~np.eye(anc_matrix.shape[0], dtype=bool)))
    if len(cs) == 0:
        return 0.0
    return float((probs[:, cs] > probs[:, ps] + eps).mean() * 100.0)


def compute_cafa_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ia_weights: Optional[np.ndarray] = None,
    anc_matrix: Optional[np.ndarray] = None,
    n_thresh: int = 99,
    fixed_thresh: Optional[float] = None,
    tp_eps: float = 0.01,
) -> Dict[str, float]:
    """Compute global CAFA Fmax, normalized Smin, Macro/Micro-AUPR, F1_pc, and TP-Viol."""
    y_true = (y_true > 0.5).astype(np.float32)
    y_prob = np.clip(y_prob.astype(np.float32), 0.0, 1.0)
    row_mask = y_true.sum(axis=1) > 0
    yt = y_true[row_mask]
    yp = y_prob[row_mask]
    n_eval, n_classes = yt.shape
    if n_eval == 0:
        return {
            "fmax": 0.0, "t_best": 0.5, "maupr": 0.0, "uaupr": 0.0,
            "smin": 0.0, "norm_smin": 0.0, "f1_pc": 0.0, "tp_viol": 0.0, "n_eval": 0,
        }

    thresholds = [fixed_thresh] if fixed_thresh is not None else np.linspace(0.01, 0.99, n_thresh)
    best_f = -1.0
    best_t = 0.5
    best_s = 1e9
    best_ns = 1e9
    pos_counts = yt.sum(axis=1)
    true_ia_total = float((yt * ia_weights[None, :]).sum(axis=1).mean()) if ia_weights is not None else 1.0
    true_ia_total = max(true_ia_total, 1e-8)

    for t in thresholds:
        pred = (yp >= t).astype(np.float32)
        tp = (pred * yt).sum(axis=1)
        n_pred = pred.sum(axis=1)
        pmask = n_pred > 0
        pr = (tp[pmask] / n_pred[pmask]).mean() if pmask.any() else 0.0
        rc = (tp / pos_counts).mean()
        f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        if f1 > best_f:
            best_f = f1
            best_t = float(t)

        if ia_weights is not None:
            ru = (((1.0 - pred) * yt) * ia_weights[None, :]).sum(axis=1).mean()
            mi = ((pred * (1.0 - yt)) * ia_weights[None, :]).sum(axis=1).mean()
            s = math.sqrt(ru * ru + mi * mi)
            if s < best_s:
                best_s = s
                best_ns = s / true_ia_total

    ap_list = [
        average_precision_score(yt[:, j], yp[:, j])
        for j in range(n_classes)
        if yt[:, j].sum() > 0
    ]
    maupr = float(np.mean(ap_list)) if ap_list else 0.0
    uaupr = float(average_precision_score(yt.ravel(), yp.ravel()))

    pred_b = (yp >= best_t).astype(np.float32)
    tp_b = (pred_b * yt).sum(axis=1)
    denom_b = pred_b.sum(axis=1) + yt.sum(axis=1)
    f1_pc = float((2.0 * tp_b / np.maximum(denom_b, 1e-8)).mean())
    tp_viol = true_path_violation_rate(yp, anc_matrix, eps=tp_eps) if anc_matrix is not None else 0.0

    return {
        "fmax": float(best_f),
        "t_best": float(best_t),
        "maupr": maupr,
        "uaupr": uaupr,
        "smin": float(best_s) if ia_weights is not None else 0.0,
        "norm_smin": float(best_ns) if ia_weights is not None else 0.0,
        "f1_pc": f1_pc,
        "tp_viol": tp_viol,
        "n_eval": int(n_eval),
    }


def evaluate_all_ontologies(
    y_true_dict: Dict[str, np.ndarray],
    y_prob_dict: Dict[str, np.ndarray],
    ia_by_ont: Dict[str, np.ndarray],
    anc_by_ont: Dict[str, np.ndarray],
    n_thresh: int = 99,
    fixed_thresh_dict: Optional[Dict[str, float]] = None,
    tp_eps: float = 0.01,
) -> Dict[str, dict]:
    """Evaluate raw and DAG-propagated predictions across MF, BP, and CC."""
    raw, prop = {}, {}
    for ont in ("mf", "bp", "cc"):
        ft = fixed_thresh_dict[ont] if fixed_thresh_dict else None
        raw[ont] = compute_cafa_metrics(
            y_true_dict[ont], y_prob_dict[ont], ia_by_ont[ont], anc_by_ont[ont],
            n_thresh=n_thresh, fixed_thresh=ft, tp_eps=tp_eps,
        )
        p_prop = propagate_scores_max(y_prob_dict[ont], anc_by_ont[ont])
        prop[ont] = compute_cafa_metrics(
            y_true_dict[ont], p_prop, ia_by_ont[ont], anc_by_ont[ont],
            n_thresh=n_thresh, fixed_thresh=None, tp_eps=tp_eps,
        )
    raw["comb_fmax"] = float(np.mean([raw[o]["fmax"] for o in ("mf", "bp", "cc")]))
    raw["comb_maupr"] = float(np.mean([raw[o]["maupr"] for o in ("mf", "bp", "cc")]))
    prop["comb_fmax"] = float(np.mean([prop[o]["fmax"] for o in ("mf", "bp", "cc")]))
    prop["comb_maupr"] = float(np.mean([prop[o]["maupr"] for o in ("mf", "bp", "cc")]))
    return {"raw": raw, "prop": prop}


def quick_fmax(yt: np.ndarray, yp: np.ndarray) -> float:
    """Fast 35-threshold CAFA Fmax for validation monitoring."""
    rm = yt.sum(axis=1) > 0
    yt, yp = yt[rm], yp[rm]
    pos = yt.sum(axis=1)
    best = 0.0
    for t in np.linspace(0.05, 0.90, 35):
        pr_m = (yp >= t).astype(np.float32)
        tp = (pr_m * yt).sum(axis=1)
        np_ = pr_m.sum(axis=1)
        pm = np_ > 0
        pr = (tp[pm] / np_[pm]).mean() if pm.any() else 0.0
        rc = (tp / pos).mean()
        f = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        if f > best:
            best = f
    return float(best)
