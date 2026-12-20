"""Train StructGOMaxChain-DualPLM on zero-overlap interface-cropped PDBch splits."""

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.annotations import GOAnnotationParser
from src.evaluation.cafa_metrics import compute_exact_ia_weights, evaluate_all_ontologies, quick_fmax
from src.model.structgo_dualplm import (
    GOHierarchyHingeLoss,
    MaskedASL,
    StructGOMaxChainDualPLM,
    compute_svd_emb,
    compute_vram_proof,
)


def load_esm_tensor(path: Path) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        obj = obj["esm_emb"]
    return obj.half()


class UnifiedPDBchDataset(Dataset):
    def __init__(self, ids, y, m, direct_idx, cropped_graphs, esm_cropped, esm_mean, pt5_mean, graph_ram, esm_ram):
        self.ids = ids
        self.y = y
        self.m = m
        self.direct_idx = direct_idx
        self.cropped_graphs = cropped_graphs
        self.esm_cropped = esm_cropped
        self.esm_mean = esm_mean
        self.pt5_mean = pt5_mean
        self.graph_ram = graph_ram
        self.esm_ram = esm_ram

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i: int):
        cid = self.ids[i]
        if cid in self.direct_idx:
            pdb, cidx, _, _ = self.direct_idx[cid]
            x, ei, ea, ci = self.graph_ram[pdb]
            esm_n = self.esm_ram[pdb]
            t_mask = ci == cidx
        else:
            x, ei, ea, ci, tgt_cidx, _ = self.cropped_graphs[cid]
            esm_n = self.esm_cropped[cid]
            t_mask = ci == tgt_cidx
        return (
            x, ei, ea, ci, t_mask, esm_n,
            self.esm_mean[cid], self.pt5_mean[cid],
            self.y["mf"][i], self.y["bp"][i], self.y["cc"][i],
            self.m["mf"][i], self.m["bp"][i], self.m["cc"][i],
        )


def collate_unified(samples):
    xs, eis, eas, cis, tms, enodes, bs = [], [], [], [], [], [], []
    esm_ms, pt5_ms, yms, ybs, ycs, mms, mbs, mcs = [], [], [], [], [], [], [], []
    off = 0
    for b_i, s in enumerate(samples):
        x, ei, ea, ci, tm, en, em, pm, ym, yb, yc, mm, mb, mc = s
        n = x.size(0)
        xs.append(x)
        eis.append(ei + off)
        eas.append(ea)
        cis.append(ci)
        tms.append(tm)
        enodes.append(en)
        bs.append(torch.full((n,), b_i, dtype=torch.long))
        esm_ms.append(em)
        pt5_ms.append(pm)
        yms.append(ym); ybs.append(yb); ycs.append(yc)
        mms.append(mm); mbs.append(mb); mcs.append(mc)
        off += n
    return (
        torch.cat(xs, 0),
        torch.cat(eis, 1),
        torch.cat(eas, 0),
        torch.cat(bs, 0),
        torch.cat(cis, 0),
        torch.cat(tms, 0),
        torch.cat(enodes, 0),
        torch.stack(esm_ms, 0),
        torch.stack(pt5_ms, 0),
        torch.from_numpy(np.stack(yms, 0)),
        torch.from_numpy(np.stack(ybs, 0)),
        torch.from_numpy(np.stack(ycs, 0)),
        torch.tensor(mms, dtype=torch.float32),
        torch.tensor(mbs, dtype=torch.float32),
        torch.tensor(mcs, dtype=torch.float32),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs-dir", type=Path, default=Path("data/graphs"))
    ap.add_argument("--esm-dir", type=Path, default=Path("data/esm2_embeddings"))
    ap.add_argument("--ann-dir", type=Path, default=Path("data/annotations"))
    ap.add_argument("--work-dir", type=Path, default=Path("data/pdbch_full"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/pdbch_full_structgo_dualplm"))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--hier-weight", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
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
    n_mf, n_bp, n_cc = len(vocabs["mf"]), len(vocabs["bp"]), len(vocabs["cc"])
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
    y_te, m_te = build_labels(te_ids)

    svd_mf = compute_svd_emb(y_tr["mf"], 256)
    svd_bp = compute_svd_emb(y_tr["bp"], 256)
    svd_cc = compute_svd_emb(y_tr["cc"], 256)
    edge_pairs = {o: [x.tolist() for x in hier.get_edges(vocabs[o])] for o in ("mf", "bp", "cc")}

    model_cfg = dict(
        node_dim=40, edge_dim=5, hidden=252, heads=6, layers=4,
        chain_emb_dim=8, max_chains=64, esm_dim=1280, pt5_dim=1024,
        n_mf=n_mf, n_bp=n_bp, n_cc=n_cc,
        svd_mf=svd_mf, svd_bp=svd_bp, svd_cc=svd_cc, dropout=0.25,
    )

    if device.type == "cuda":
        vram_res = compute_vram_proof(model_cfg, device)
        (args.out_dir / "vram_proof.json").write_text(json.dumps(vram_res, indent=2))
        print("VRAM proof:", vram_res, flush=True)
    else:
        vram_res = {}

    if args.smoke_only:
        return

    direct_idx = json.loads((args.work_dir / "pdbch_full_direct_index.json").read_text())
    cropped_graphs = torch.load(args.work_dir / "graphs_cropped_v10.pt", map_location="cpu", weights_only=False)
    esm_cropped = torch.load(args.work_dir / "esm2_cropped_all.pt", map_location="cpu", weights_only=True)
    esm_mean = torch.load(args.work_dir / "pdbch_full_esm2_mean.pt", map_location="cpu", weights_only=True)
    pt5_mean = torch.load(args.work_dir / "pdbch_full_prott5_mean.pt", map_location="cpu", weights_only=True)

    by_batch = defaultdict(set)
    for cid in set(tr_ids) | set(va_ids) | set(te_ids):
        if cid in direct_idx:
            pdb, _, bname, gi = direct_idx[cid]
            by_batch[bname].add((pdb, gi))

    graph_ram, esm_ram = {}, {}
    for bi, (bname, items) in enumerate(sorted(by_batch.items()), 1):
        gs = torch.load(args.graphs_dir / bname, map_location="cpu", weights_only=False)
        for pdb, gi in items:
            if pdb not in graph_ram:
                g = gs[gi]
                graph_ram[pdb] = (g.x.half(), g.edge_index.int(), g.edge_attr.half(), g.chain_idx.short())
                esm_ram[pdb] = load_esm_tensor(args.esm_dir / f"{pdb}.pt")
        if bi % 80 == 0 or bi == len(by_batch):
            print(f"  Preloaded {bi}/{len(by_batch)} batches ({len(graph_ram)} PDBs)", flush=True)

    tr_ds = UnifiedPDBchDataset(tr_ids, y_tr, m_tr, direct_idx, cropped_graphs, esm_cropped, esm_mean, pt5_mean, graph_ram, esm_ram)
    va_ds = UnifiedPDBchDataset(va_ids, y_va, m_va, direct_idx, cropped_graphs, esm_cropped, esm_mean, pt5_mean, graph_ram, esm_ram)
    te_ds = UnifiedPDBchDataset(te_ids, y_te, m_te, direct_idx, cropped_graphs, esm_cropped, esm_mean, pt5_mean, graph_ram, esm_ram)

    # num_workers=0 avoids fork copy-on-write duplication of preloaded RAM graphs
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate_unified)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_unified)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate_unified)

    model = StructGOMaxChainDualPLM(**model_cfg, grad_ckpt=args.grad_ckpt).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    cfg_save = {k: v for k, v in model_cfg.items() if not k.startswith("svd_")}
    cfg_save["params"] = n_params
    (args.out_dir / "model_config.json").write_text(json.dumps(cfg_save, indent=2))
    print(f"StructGOMaxChainDualPLM params={n_params:,} epochs={args.epochs} bs={args.batch_size}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    crit = MaskedASL(gamma_neg=1.0, gamma_pos=0.0)
    h_mf = GOHierarchyHingeLoss(*edge_pairs["mf"]).to(device)
    h_bp = GOHierarchyHingeLoss(*edge_pairs["bp"]).to(device)
    h_cc = GOHierarchyHingeLoss(*edge_pairs["cc"]).to(device)

    @torch.no_grad()
    def predict(m, loader):
        m.eval()
        out = {"mf": [], "bp": [], "cc": []}
        for batch_t in loader:
            x, ei, ea, b, ci, tm, en, em, pm = [t.to(device, non_blocking=True) for t in batch_t[:9]]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lm, lb, lc = m(x.float(), ei.long(), ea.float(), b, ci.long(), tm, en.float(), em.float(), pm.float())
            out["mf"].append(torch.sigmoid(lm.float()).cpu().numpy())
            out["bp"].append(torch.sigmoid(lb.float()).cpu().numpy())
            out["cc"].append(torch.sigmoid(lc.float()).cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}

    best_scores = {"ov_ema": -1.0, "ov_raw": -1.0, "mf": -1.0, "bp": -1.0, "cc": -1.0}
    best_epochs, history = {}, []

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        tot_loss = tot_h = 0.0
        nb = 0
        for batch_t in tr_loader:
            x, ei, ea, b, ci, tm, en, em, pm, ym, yb, yc, mm, mb, mc = [t.to(device, non_blocking=True) for t in batch_t]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lm, lb, lc = model(x.float(), ei.long(), ea.float(), b, ci.long(), tm, en.float(), em.float(), pm.float())
                loss_asl = crit(lm.float(), ym, mm) + crit(lb.float(), yb, mb) + crit(lc.float(), yc, mc)
                loss_hier = h_mf(lm.float(), mm) + h_bp(lb.float(), mb) + h_cc(lc.float(), mc)
                loss = loss_asl + args.hier_weight * loss_hier
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for ep_p, mp_p in zip(ema.parameters(), model.parameters()):
                    ep_p.data.mul_(args.ema_decay).add_(mp_p.data, alpha=1.0 - args.ema_decay)
                for eb, mb_ in zip(ema.buffers(), model.buffers()):
                    eb.data.copy_(mb_.data)
            tot_loss += float(loss.item())
            tot_h += float(loss_hier.item())
            nb += 1
        sched.step()

        va_ema = predict(ema, va_loader)
        fm, fb, fc = (quick_fmax(y_va[o], va_ema[o]) for o in ("mf", "bp", "cc"))
        comb = (fm + fb + fc) / 3.0
        tags = []
        if comb > best_scores["ov_ema"]:
            best_scores["ov_ema"], best_epochs["ov_ema"] = comb, ep
            torch.save(ema.state_dict(), args.out_dir / "best_overall_ema.pt")
            tags.append("*OV_EMA")
        for o, sc in (("mf", fm), ("bp", fb), ("cc", fc)):
            if sc > best_scores[o]:
                best_scores[o], best_epochs[o] = sc, ep
                torch.save(ema.state_dict(), args.out_dir / f"best_{o}_ema.pt")
                tags.append(f"*{o.upper()}")

        if ep >= 5 and (ep % 5 == 0 or ep >= args.epochs - 5):
            va_raw = predict(model, va_loader)
            rcomb = float(np.mean([quick_fmax(y_va[o], va_raw[o]) for o in ("mf", "bp", "cc")]))
            if rcomb > best_scores["ov_raw"]:
                best_scores["ov_raw"], best_epochs["ov_raw"] = rcomb, ep
                torch.save(model.state_dict(), args.out_dir / "best_overall_raw.pt")
                tags.append("*OV_RAW")

        dt = time.time() - t_ep
        print(
            f"Ep {ep:02d}/{args.epochs} ({dt:.1f}s) | loss={tot_loss/nb:.5f} hier={tot_h/nb:.5f} | "
            f"val_EMA: MF={fm:.4f} BP={fb:.4f} CC={fc:.4f} Comb={comb:.4f} {' '.join(tags)}",
            flush=True,
        )
        history.append({"ep": ep, "loss": tot_loss / nb, "hier": tot_h / nb, "mf": fm, "bp": fb, "cc": fc, "comb": comb, "dt": dt})
        if ep % 5 == 0 or ep == args.epochs:
            (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))

    def eval_ckpt(fn: str):
        p = args.out_dir / fn
        if not p.exists():
            return None, None, None
        m = StructGOMaxChainDualPLM(**model_cfg, grad_ckpt=False).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        vp, tp = predict(m, va_loader), predict(m, te_loader)
        return vp, tp, evaluate_all_ontologies(y_te, tp, ia_by_ont, anc_by_ont)

    vp_ov, tp_ov, res_ov = eval_ckpt("best_overall_ema.pt")
    np.savez_compressed(args.out_dir / "val_probs_overall_ema.npz", **vp_ov)
    np.savez_compressed(args.out_dir / "test_probs_overall_ema.npz", **tp_ov)

    vp_raw, tp_raw, res_raw = eval_ckpt("best_overall_raw.pt")
    if tp_raw is not None:
        np.savez_compressed(args.out_dir / "val_probs_overall_raw.npz", **vp_raw)
        np.savez_compressed(args.out_dir / "test_probs_overall_raw.npz", **tp_raw)

    vp_po, tp_po = {}, {}
    for o in ("mf", "bp", "cc"):
        vo, to, _ = eval_ckpt(f"best_{o}_ema.pt")
        vp_po[o], tp_po[o] = vo[o], to[o]
    np.savez_compressed(args.out_dir / "val_probs_peront_ema.npz", **vp_po)
    np.savez_compressed(args.out_dir / "test_probs_peront_ema.npz", **tp_po)
    res_po = evaluate_all_ontologies(y_te, tp_po, ia_by_ont, anc_by_ont)

    summary = {
        "params": n_params,
        "best_epochs": best_epochs,
        "best_val_scores": best_scores,
        "vram_proof": vram_res,
        "test_overall_ema": res_ov,
        "test_overall_raw": res_raw,
        "test_peront_ema": res_po,
    }
    (args.out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"Done in {time.time()-t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
