"""Train controlled (ESM2+ProtT5)+MLP and train-only Dual-pLM k-NN baselines."""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.annotations import GOAnnotationParser
from src.evaluation.cafa_metrics import compute_exact_ia_weights, evaluate_all_ontologies, quick_fmax
from src.model.structgo_dualplm import MaskedASL


class DualPLMMLP(nn.Module):
    def __init__(self, d_esm: int = 1280, d_pt5: int = 1024, n_mf: int = 489, n_bp: int = 1943, n_cc: int = 320):
        super().__init__()
        self.ln_e = nn.LayerNorm(d_esm)
        self.ln_p = nn.LayerNorm(d_pt5)
        self.trunk = nn.Sequential(
            nn.Linear(d_esm + d_pt5, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(768, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.h_mf = nn.Linear(384, n_mf)
        self.h_bp = nn.Linear(384, n_bp)
        self.h_cc = nn.Linear(384, n_cc)

    def forward(self, e: torch.Tensor, p: torch.Tensor):
        h = self.trunk(torch.cat([self.ln_e(e), self.ln_p(p)], dim=-1))
        return self.h_mf(h), self.h_bp(h), self.h_cc(h)


def knn_predict(sim: np.ndarray, y_bank: np.ndarray, m_bank: np.ndarray, k: int = 10, tau: float = 0.03) -> np.ndarray:
    idx_valid = np.where(m_bank > 0.5)[0]
    sim_v = sim[:, idx_valid]
    y_v = y_bank[idx_valid]
    k_eff = min(k, sim_v.shape[1])
    top_idx = np.argpartition(-sim_v, k_eff - 1, axis=1)[:, :k_eff]
    top_s = np.take_along_axis(sim_v, top_idx, axis=1)
    top_s = top_s - top_s.max(axis=1, keepdims=True)
    w = np.exp(top_s / tau).astype(np.float32)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
    out = np.zeros((sim.shape[0], y_bank.shape[1]), dtype=np.float32)
    for i in range(sim.shape[0]):
        out[i] = w[i] @ y_v[top_idx[i]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("data/pdbch_full"))
    ap.add_argument("--ann-dir", type=Path, default=Path("data/annotations"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/pdbch_full_dualplm_mlp"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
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
        m = {o: np.zeros((len(ids),), dtype=np.float32) for o in ("mf", "bp", "cc")}
        for i, cid in enumerate(ids):
            raw = get_terms(cid)
            all_t = set(raw)
            for t in raw:
                all_t.update(hier.get_ancestors(t))
            for o in ("mf", "bp", "cc"):
                hit = False
                for t in all_t:
                    idx = t2i[o].get(t)
                    if idx is not None:
                        y[o][i, idx] = 1.0
                        hit = True
                if hit:
                    m[o][i] = 1.0
        return y, m

    y_tr, m_tr = build_labels(tr_ids)
    y_va, m_va = build_labels(va_ids)
    y_te, _ = build_labels(te_ids)

    esm_dict = torch.load(args.work_dir / "pdbch_full_esm2_mean.pt", map_location="cpu", weights_only=True)
    pt5_dict = torch.load(args.work_dir / "pdbch_full_prott5_mean.pt", map_location="cpu", weights_only=True)
    stack = lambda ids: (
        torch.stack([esm_dict[c].float() for c in ids]),
        torch.stack([pt5_dict[c].float() for c in ids]),
    )
    e_tr, p_tr = stack(tr_ids)
    e_va, p_va = stack(va_ids)
    e_te, p_te = stack(te_ids)

    n_mf, n_bp, n_cc = len(vocabs["mf"]), len(vocabs["bp"]), len(vocabs["cc"])
    model = DualPLMMLP(1280, 1024, n_mf, n_bp, n_cc).to(device)
    ema = copy.deepcopy(model).eval()
    for param in ema.parameters():
        param.requires_grad_(False)
    n_params = sum(param.numel() for param in model.parameters())

    tr_loader = DataLoader(
        TensorDataset(
            e_tr, p_tr,
            torch.from_numpy(y_tr["mf"]), torch.from_numpy(y_tr["bp"]), torch.from_numpy(y_tr["cc"]),
            torch.from_numpy(m_tr["mf"]), torch.from_numpy(m_tr["bp"]), torch.from_numpy(m_tr["cc"]),
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    crit = MaskedASL(gamma_neg=1.0, gamma_pos=0.0)
    ema_decay = 0.995

    @torch.no_grad()
    def predict(m, e_t, p_t):
        m.eval()
        out = {"mf": [], "bp": [], "cc": []}
        for i in range(0, len(e_t), 512):
            lm, lb, lc = m(e_t[i:i + 512].to(device), p_t[i:i + 512].to(device))
            out["mf"].append(torch.sigmoid(lm).cpu().numpy())
            out["bp"].append(torch.sigmoid(lb).cpu().numpy())
            out["cc"].append(torch.sigmoid(lc).cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}

    best_scores = {"overall": -1.0, "mf": -1.0, "bp": -1.0, "cc": -1.0}
    best_epochs = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for e, p, ym, yb, yc, mm, mb, mc in tr_loader:
            e, p = e.to(device), p.to(device)
            ym, yb, yc = ym.to(device), yb.to(device), yc.to(device)
            mm, mb, mc = mm.to(device), mb.to(device), mc.to(device)
            opt.zero_grad(set_to_none=True)
            lm, lb, lc = model(e, p)
            loss = crit(lm, ym, mm) + crit(lb, yb, mb) + crit(lc, yc, mc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for ep_p, mp_p in zip(ema.parameters(), model.parameters()):
                    ep_p.data.mul_(ema_decay).add_(mp_p.data, alpha=1.0 - ema_decay)
            tot += float(loss.item())
            nb += 1
        sched.step()

        vp = predict(ema, e_va, p_va)
        scores = {o: quick_fmax(y_va[o], vp[o]) for o in ("mf", "bp", "cc")}
        comb = float(np.mean(list(scores.values())))
        if comb > best_scores["overall"]:
            best_scores["overall"], best_epochs["overall"] = comb, ep
            torch.save(ema.state_dict(), args.out_dir / "best_overall_ema.pt")
        for o, sc in scores.items():
            if sc > best_scores[o]:
                best_scores[o], best_epochs[o] = sc, ep
                torch.save(ema.state_dict(), args.out_dir / f"best_{o}_ema.pt")
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"Ep {ep:02d}/{args.epochs} | loss={tot/nb:.5f} | "
                f"val_EMA: MF={scores['mf']:.4f} BP={scores['bp']:.4f} CC={scores['cc']:.4f} Comb={comb:.4f}",
                flush=True,
            )

    def load_predict(fn):
        m = DualPLMMLP(1280, 1024, n_mf, n_bp, n_cc).to(device)
        m.load_state_dict(torch.load(args.out_dir / fn, map_location=device, weights_only=True))
        return predict(m, e_va, p_va), predict(m, e_te, p_te)

    vp_ov, tp_ov = load_predict("best_overall_ema.pt")
    np.savez_compressed(args.out_dir / "val_probs_overall_ema.npz", **vp_ov)
    np.savez_compressed(args.out_dir / "test_probs_overall_ema.npz", **tp_ov)

    vp_po, tp_po = {}, {}
    for o in ("mf", "bp", "cc"):
        vo, to = load_predict(f"best_{o}_ema.pt")
        vp_po[o], tp_po[o] = vo[o], to[o]
    np.savez_compressed(args.out_dir / "val_probs_peront_ema.npz", **vp_po)
    np.savez_compressed(args.out_dir / "test_probs_peront_ema.npz", **tp_po)

    # Train-only Dual-pLM k-NN
    norm_cat = lambda e, p: F.normalize(
        torch.cat([F.normalize(e.float(), dim=-1), F.normalize(p.float(), dim=-1)], dim=-1), dim=-1
    ).to(device)
    z_tr, z_va, z_te = norm_cat(e_tr, p_tr), norm_cat(e_va, p_va), norm_cat(e_te, p_te)
    sim_va = (z_va @ z_tr.T).cpu().numpy()
    sim_te = (z_te @ z_tr.T).cpu().numpy()

    knn_cfg, vp_knn, tp_knn = {}, {}, {}
    for o in ("mf", "bp", "cc"):
        best_f, best_cfg = -1.0, (10, 0.03)
        for k in (10, 20, 40, 80):
            for tau in (0.03, 0.05, 0.08, 0.12):
                f = quick_fmax(y_va[o], knn_predict(sim_va, y_tr[o], m_tr[o], k=k, tau=tau))
                if f > best_f:
                    best_f, best_cfg = f, (k, tau)
        knn_cfg[o] = {"k": best_cfg[0], "tau": best_cfg[1], "val_fmax": best_f}
        vp_knn[o] = knn_predict(sim_va, y_tr[o], m_tr[o], k=best_cfg[0], tau=best_cfg[1])
        tp_knn[o] = knn_predict(sim_te, y_tr[o], m_tr[o], k=best_cfg[0], tau=best_cfg[1])

    np.savez_compressed(args.out_dir / "val_probs_knn.npz", **vp_knn)
    np.savez_compressed(args.out_dir / "test_probs_knn.npz", **tp_knn)

    summary = {
        "params": n_params,
        "best_epochs": best_epochs,
        "best_val_scores": best_scores,
        "knn_cfg": knn_cfg,
        "test_overall_ema": evaluate_all_ontologies(y_te, tp_ov, ia_by_ont, anc_by_ont),
        "test_peront_ema": evaluate_all_ontologies(y_te, tp_po, ia_by_ont, anc_by_ont),
        "test_knn": evaluate_all_ontologies(y_te, tp_knn, ia_by_ont, anc_by_ont),
    }
    (args.out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved Dual-pLM MLP & k-NN results to {args.out_dir} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
