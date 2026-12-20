"""Evaluate standalone models and validation-tuned blends on zero-overlap PDBch test set."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.annotations import GOAnnotationParser
from src.evaluation.cafa_metrics import (
    compute_exact_ia_weights,
    evaluate_all_ontologies,
    propagate_scores_max,
    quick_fmax,
    true_path_violation_rate,
)


def load_npz(path: Path):
    d = np.load(path)
    return {o: d[o].astype(np.float32) for o in ("mf", "bp", "cc")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("data/pdbch_full"))
    ap.add_argument("--ann-dir", type=Path, default=Path("data/annotations"))
    ap.add_argument("--mlp-dir", type=Path, default=Path("results/pdbch_full_dualplm_mlp"))
    ap.add_argument("--sg-dir", type=Path, default=Path("results/pdbch_full_structgo_dualplm"))
    args = ap.parse_args()

    t0 = time.time()
    split_dir = args.work_dir / "splits_pdbch_full"
    read_split = lambda fn: [l.strip() for l in (split_dir / fn).read_text().splitlines() if l.strip()]
    tr_ids, va_ids, te_ids = read_split("train.txt"), read_split("valid.txt"), read_split("test.txt")

    parser = GOAnnotationParser(str(args.ann_dir / "nrPDB-GO_2019.06.18_annot.tsv"), min_count=0)
    vocabs = {"mf": sorted(parser.mf_terms), "bp": sorted(parser.bp_terms), "cc": sorted(parser.cc_terms)}
    ann_u = {k.upper(): v for k, v in parser.annotations.items()}

    def get_terms(cid: str):
        v = parser.annotations.get(cid)
        if v is None:
            v = ann_u.get(cid.upper(), {})
        if isinstance(v, dict):
            s = set()
            for lst in v.values():
                s.update(lst)
            return s
        return set(v)

    hier, ia_by_ont, _ = compute_exact_ia_weights(
        str(args.ann_dir / "go-basic.obo"), {c: get_terms(c) for c in tr_ids}, vocabs
    )
    anc_by_ont = {o: hier.get_ancestor_matrix(vocabs[o]).astype(np.float32) for o in ("mf", "bp", "cc")}
    t2i = {o: {t: i for i, t in enumerate(vocabs[o])} for o in ("mf", "bp", "cc")}

    def build_labels(ids):
        y = {o: np.zeros((len(ids), len(vocabs[o])), dtype=np.float32) for o in ("mf", "bp", "cc")}
        for i, cid in enumerate(ids):
            raw = get_terms(cid)
            all_t = set(raw)
            for t in raw:
                all_t.update(hier.get_ancestors(t))
            for o in ("mf", "bp", "cc"):
                for t in all_t:
                    idx = t2i[o].get(t)
                    if idx is not None:
                        y[o][i, idx] = 1.0
        return y

    y_va, y_te = build_labels(va_ids), build_labels(te_ids)

    _, te_mlp_ov = load_npz(args.mlp_dir / "val_probs_overall_ema.npz"), load_npz(args.mlp_dir / "test_probs_overall_ema.npz")
    va_mlp_po, te_mlp_po = load_npz(args.mlp_dir / "val_probs_peront_ema.npz"), load_npz(args.mlp_dir / "test_probs_peront_ema.npz")
    va_knn, te_knn = load_npz(args.mlp_dir / "val_probs_knn.npz"), load_npz(args.mlp_dir / "test_probs_knn.npz")
    _, te_sg_ov = load_npz(args.sg_dir / "val_probs_overall_ema.npz"), load_npz(args.sg_dir / "test_probs_overall_ema.npz")
    va_sg_po, te_sg_po = load_npz(args.sg_dir / "val_probs_peront_ema.npz"), load_npz(args.sg_dir / "test_probs_peront_ema.npz")

    results = {
        "mlp_ov_ema": evaluate_all_ontologies(y_te, te_mlp_ov, ia_by_ont, anc_by_ont),
        "mlp_po_ema": evaluate_all_ontologies(y_te, te_mlp_po, ia_by_ont, anc_by_ont),
        "knn": evaluate_all_ontologies(y_te, te_knn, ia_by_ont, anc_by_ont),
        "structgo_ov_ema": evaluate_all_ontologies(y_te, te_sg_ov, ia_by_ont, anc_by_ont),
        "structgo_po_ema": evaluate_all_ontologies(y_te, te_sg_po, ia_by_ont, anc_by_ont),
    }

    raw_path = args.sg_dir / "test_probs_overall_raw.npz"
    if raw_path.exists():
        results["structgo_ov_raw"] = evaluate_all_ontologies(y_te, load_npz(raw_path), ia_by_ont, anc_by_ont)

    results["structgo_plus_mlp_50"] = evaluate_all_ontologies(
        y_te, {o: 0.5 * te_sg_po[o] + 0.5 * te_mlp_po[o] for o in ("mf", "bp", "cc")}, ia_by_ont, anc_by_ont
    )

    # Val-tuned StructGO + k-NN
    w_sg_knn, te_sg_knn = {}, {}
    for o in ("mf", "bp", "cc"):
        best_f, best_a = -1.0, 0.0
        for a in np.linspace(0.0, 0.7, 15):
            f = quick_fmax(y_va[o], (1.0 - a) * va_sg_po[o] + a * va_knn[o])
            if f > best_f:
                best_f, best_a = f, float(a)
        w_sg_knn[o] = {"alpha_knn": best_a, "val_fmax": best_f}
        te_sg_knn[o] = (1.0 - best_a) * te_sg_po[o] + best_a * te_knn[o]
    results["structgo_plus_knn"] = evaluate_all_ontologies(y_te, te_sg_knn, ia_by_ont, anc_by_ont)

    # Val-tuned 3-Way Blend (StructGO + MLP + k-NN)
    w_3way, te_3way = {}, {}
    for o in ("mf", "bp", "cc"):
        best_f, best_w = -1.0, (1.0, 0.0, 0.0)
        for ws in np.linspace(0.2, 0.8, 7):
            for wm in np.linspace(0.0, 0.6, 7):
                wk = round(1.0 - ws - wm, 6)
                if wk < -1e-6 or wk > 0.7:
                    continue
                wk = max(0.0, wk)
                f = quick_fmax(y_va[o], ws * va_sg_po[o] + wm * va_mlp_po[o] + wk * va_knn[o])
                if f > best_f:
                    best_f, best_w = f, (float(ws), float(wm), float(wk))
        w_3way[o] = {"w_sg": best_w[0], "w_mlp": best_w[1], "w_knn": best_w[2], "val_fmax": best_f}
        te_3way[o] = best_w[0] * te_sg_po[o] + best_w[1] * te_mlp_po[o] + best_w[2] * te_knn[o]
    results["blend_3way"] = evaluate_all_ontologies(y_te, te_3way, ia_by_ont, anc_by_ont)

    prop_tpv_check = {
        o: true_path_violation_rate(propagate_scores_max(te_sg_ov[o], anc_by_ont[o]), anc_by_ont[o])
        for o in ("mf", "bp", "cc")
    }
    out = {
        "n_test": len(te_ids),
        "n_val": len(va_ids),
        "weights_sg_knn": w_sg_knn,
        "weights_3way": w_3way,
        "prop_tpv_check": prop_tpv_check,
        "metrics": results,
    }
    out_file = args.sg_dir / "final_comparison.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_file} ({time.time()-t0:.1f}s) | Prop TP-Viol={prop_tpv_check}", flush=True)


if __name__ == "__main__":
    main()
