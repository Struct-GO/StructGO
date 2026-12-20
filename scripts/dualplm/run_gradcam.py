"""Post-hoc Grad-CAM and native attention interpretability analysis for StructGOMaxChain-DualPLM."""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.annotations import GOAnnotationParser
from src.evaluation.cafa_metrics import compute_exact_ia_weights
from src.model.structgo_dualplm import StructGOMaxChainDualPLM


def load_esm_tensor(path: Path) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        obj = obj["esm_emb"]
    return obj.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs-dir", type=Path, default=Path("data/graphs"))
    ap.add_argument("--esm-dir", type=Path, default=Path("data/esm2_embeddings"))
    ap.add_argument("--ann-dir", type=Path, default=Path("data/annotations"))
    ap.add_argument("--work-dir", type=Path, default=Path("data/pdbch_full"))
    ap.add_argument("--model-dir", type=Path, default=Path("results/pdbch_full_structgo_dualplm"))
    ap.add_argument("--n-cases", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.model_dir / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)

    split_dir = args.work_dir / "splits_pdbch_full"
    read_split = lambda fn: [l.strip() for l in (split_dir / fn).read_text().splitlines() if l.strip()]
    tr_ids, te_ids = read_split("train.txt"), read_split("test.txt")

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

    hier, _, _ = compute_exact_ia_weights(
        str(args.ann_dir / "go-basic.obo"), {c: get_terms(c) for c in tr_ids}, vocabs
    )
    go_names, cur_id = {}, None
    for line in (args.ann_dir / "go-basic.obo").read_text().splitlines():
        if line.startswith("id: GO:"):
            cur_id = line[4:].strip()
        elif line.startswith("name: ") and cur_id:
            go_names[cur_id] = line[6:].strip()
        elif line == "[Term]":
            cur_id = None

    cfg = json.loads((args.model_dir / "model_config.json").read_text())
    cfg.pop("params", None)
    model = StructGOMaxChainDualPLM(**cfg, grad_ckpt=False).to(device)
    model.load_state_dict(torch.load(args.model_dir / "best_overall_ema.pt", map_location=device, weights_only=True))
    model.eval()

    direct_idx = json.loads((args.work_dir / "pdbch_full_direct_index.json").read_text())
    cropped_graphs = torch.load(args.work_dir / "graphs_cropped_v10.pt", map_location="cpu", weights_only=False)
    esm_cropped = torch.load(args.work_dir / "esm2_cropped_all.pt", map_location="cpu", weights_only=True)
    esm_mean = torch.load(args.work_dir / "pdbch_full_esm2_mean.pt", map_location="cpu", weights_only=True)
    pt5_mean = torch.load(args.work_dir / "pdbch_full_prott5_mean.pt", map_location="cpu", weights_only=True)
    tp = np.load(args.model_dir / "test_probs_overall_ema.npz")
    t2i = {o: {t: i for i, t in enumerate(vocabs[o])} for o in ("mf", "bp", "cc")}

    def load_sample(cid: str):
        if cid in direct_idx:
            pdb, cidx, bname, gi = direct_idx[cid]
            g = torch.load(args.graphs_dir / bname, map_location="cpu", weights_only=False)[gi]
            x, ei, ea, ci = g.x.float(), g.edge_index.long(), g.edge_attr.float(), g.chain_idx.long()
            en = load_esm_tensor(args.esm_dir / f"{pdb}.pt")
            tm = ci == cidx
        else:
            x, ei, ea, ci, tgt_cidx, _ = cropped_graphs[cid]
            x, ei, ea, ci = x.float(), ei.long(), ea.float(), ci.long()
            en = esm_cropped[cid].float()
            tm = ci == tgt_cidx
        return x, ei, ea, ci, tm, en, esm_mean[cid].float(), pt5_mean[cid].float()

    candidates, batch_cache = [], {}
    for idx_i, cid in enumerate(te_ids):
        if cid in direct_idx:
            _, _, bname, gi = direct_idx[cid]
            if bname not in batch_cache:
                if len(batch_cache) > 20:
                    continue
                batch_cache[bname] = torch.load(args.graphs_dir / bname, map_location="cpu", weights_only=False)
            n_ch = int(len(torch.unique(batch_cache[bname][gi].chain_idx)))
        else:
            n_ch = int(len(torch.unique(cropped_graphs[cid][3])))

        all_t = set(get_terms(cid))
        for t in list(all_t):
            all_t.update(hier.get_ancestors(t))
        mf_best, cc_best = (-1.0, None), (-1.0, None)
        for t in all_t:
            if t in t2i["mf"] and t not in ("GO:0003674", "GO:0005488", "GO:0003824"):
                j = t2i["mf"][t]
                if float(tp["mf"][idx_i, j]) > mf_best[0]:
                    mf_best = (float(tp["mf"][idx_i, j]), j)
            if t in t2i["cc"] and t not in ("GO:0005575", "GO:0110165", "GO:0005622"):
                j = t2i["cc"][t]
                if float(tp["cc"][idx_i, j]) > cc_best[0]:
                    cc_best = (float(tp["cc"][idx_i, j]), j)
        if mf_best[1] is not None and cc_best[1] is not None and mf_best[0] > 0.75 and cc_best[0] > 0.75:
            candidates.append((n_ch, mf_best[0] + cc_best[0], cid, mf_best[1], cc_best[1]))

    candidates.sort(key=lambda r: (r[0] >= 2, r[1]), reverse=True)
    selected = candidates[:args.n_cases]

    def compute_gradcam(cid: str, ont: str, term_idx: int):
        x, ei, ea, ci, tm, en, em, pm = load_sample(cid)
        x, ei, ea, ci, tm, en = (t.to(device) for t in (x, ei, ea, ci, tm, en))
        em, pm = em.unsqueeze(0).to(device), pm.unsqueeze(0).to(device)
        b = torch.zeros(x.size(0), dtype=torch.long, device=device)

        model.zero_grad(set_to_none=True)
        lm, lb, lc, extras = model(x, ei, ea, b, ci, tm, en, em, pm, return_extras=True)
        h_out = extras["h_out"]
        h_out.retain_grad()
        score = {"mf": lm, "bp": lb, "cc": lc}[ont][0, term_idx]
        score.backward()

        alpha = h_out.grad.detach().mean(dim=0, keepdim=True)
        cam_all = F.relu((h_out.detach() * alpha).sum(dim=-1)).cpu().numpy()
        cam_norm = cam_all / cam_all.max() if cam_all.max() > 0 else cam_all
        tm_np = tm.cpu().numpy()

        mf_attn = extras["mf_attn"].detach().mean(dim=-1).cpu().numpy()
        mf_attn_norm = mf_attn / mf_attn.max() if mf_attn.max() > 0 else mf_attn
        cc_attn = extras["cc_attn"].detach().cpu().numpy() if extras["cc_attn"] is not None else np.array([1.0])

        src, dst = ei[0].cpu().numpy(), ei[1].cpu().numpy()
        ci_np = ci.cpu().numpy()
        inter_edges = ci_np[src] != ci_np[dst]
        inter_nodes = np.zeros(x.size(0), dtype=bool)
        inter_nodes[src[inter_edges]] = True
        inter_nodes[dst[inter_edges]] = True
        return cam_norm[tm_np], mf_attn_norm, cc_attn, inter_nodes[tm_np], float(torch.sigmoid(score).item()), int(len(np.unique(ci_np)))

    case_results, enrich_cc, top10_mf, rhos_mf = [], [], [], []
    for _, _, cid, mf_j, cc_j in selected:
        mf_term, cc_term = vocabs["mf"][mf_j], vocabs["cc"][cc_j]
        cam_mf, mf_attn, cc_attn, inter_tgt, p_mf, n_ch_real = compute_gradcam(cid, "mf", mf_j)
        cam_cc, _, _, _, p_cc, _ = compute_gradcam(cid, "cc", cc_j)
        k10 = max(1, int(round(0.10 * len(cam_mf))))
        top10_frac = float(np.sort(cam_mf)[-k10:].sum() / max(cam_mf.sum(), 1e-8))
        top10_mf.append(top10_frac)
        rho, _ = spearmanr(cam_mf, mf_attn)
        if not np.isnan(rho):
            rhos_mf.append(float(rho))
        enrich = None
        if inter_tgt.any() and (~inter_tgt).any() and cam_cc[inter_tgt].mean() > 0:
            enrich = float(cam_cc[inter_tgt].mean() / max(cam_cc[~inter_tgt].mean(), 1e-8))
            enrich_cc.append(enrich)
        case_results.append({
            "chain_id": cid, "num_chains": n_ch_real, "target_len": int(len(cam_mf)),
            "n_interface_residues": int(inter_tgt.sum()),
            "mf_term": mf_term, "mf_name": go_names.get(mf_term, ""), "mf_prob": p_mf,
            "mf_top10_mass": top10_frac, "mf_gradcam_vs_attn_spearman": float(rho) if not np.isnan(rho) else 0.0,
            "cc_term": cc_term, "cc_name": go_names.get(cc_term, ""), "cc_prob": p_cc,
            "cc_interface_enrichment": enrich,
            "cc_chain_attn_weights": [round(float(w), 4) for w in cc_attn[:12]],
            "cam_mf": cam_mf.tolist(), "mf_attn": mf_attn.tolist(),
            "cam_cc": cam_cc.tolist(), "inter_tgt": inter_tgt.astype(int).tolist(),
        })

    n_plot = min(4, len(case_results))
    if n_plot > 0:
        fig, axes = plt.subplots(n_plot, 2, figsize=(13, 3.0 * n_plot), dpi=160)
        if n_plot == 1:
            axes = np.array([axes])
        for i in range(n_plot):
            cr = case_results[i]
            res = np.arange(1, cr["target_len"] + 1)
            ax1, ax2 = axes[i, 0], axes[i, 1]
            ax1.plot(res, cr["cam_mf"], color="#d62728", lw=1.2, label="Grad-CAM (MF)")
            ax1.plot(res, cr["mf_attn"], color="#1f77b4", lw=1.0, alpha=0.8, label="MF Motif Attn")
            ax1.set_title(f"{cr['chain_id']} (C={cr['num_chains']}) — MF: {cr['mf_term']} ({cr['mf_name'][:34]}) p={cr['mf_prob']:.2f}", fontsize=9)
            ax1.set_ylabel("Norm. Importance", fontsize=8)
            ax1.set_ylim(-0.03, 1.08)
            if i == 0:
                ax1.legend(fontsize=7, loc="upper right")
            if i == n_plot - 1:
                ax1.set_xlabel("Target Chain Residue Index", fontsize=8)

            ax2.plot(res, cr["cam_cc"], color="#2ca02c", lw=1.2, label="Grad-CAM (CC)")
            inter = np.array(cr["inter_tgt"]) > 0
            if inter.any():
                ax2.fill_between(res, 0, 1.05, where=inter, color="#ff7f0e", alpha=0.18, label="Inter-Chain Interface")
            enr_txt = f"enrich={cr['cc_interface_enrichment']:.2f}x" if cr["cc_interface_enrichment"] else f"iface={cr['n_interface_residues']}"
            ax2.set_title(f"{cr['chain_id']} — CC: {cr['cc_term']} ({cr['cc_name'][:32]}) p={cr['cc_prob']:.2f} [{enr_txt}]", fontsize=9)
            ax2.set_ylim(-0.03, 1.08)
            if i == 0:
                ax2.legend(fontsize=7, loc="upper right")
            if i == n_plot - 1:
                ax2.set_xlabel("Target Chain Residue Index", fontsize=8)

        fig.suptitle("StructGOMaxChain-DualPLM: Post-Hoc Grad-CAM & Native Attention Case Studies", fontsize=12, y=1.01)
        fig.tight_layout()
        fig.savefig(out_dir / "gradcam_case_studies.png", bbox_inches="tight", dpi=180)
        plt.close(fig)

    summary = {
        "n_cases": len(case_results),
        "mean_mf_top10_mass": float(np.mean(top10_mf)) if top10_mf else 0.0,
        "mean_mf_gradcam_vs_attn_spearman": float(np.mean(rhos_mf)) if rhos_mf else 0.0,
        "mean_cc_interface_enrichment": float(np.mean(enrich_cc)) if enrich_cc else 0.0,
        "n_multichain_cc_cases": len(enrich_cc),
        "cases": [{k: v for k, v in cr.items() if k not in ("cam_mf", "mf_attn", "cam_cc", "inter_tgt")} for cr in case_results],
    }
    (out_dir / "gradcam_results.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved Grad-CAM outputs to {out_dir} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
