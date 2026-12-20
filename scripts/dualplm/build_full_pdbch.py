"""Build zero-complex-leakage official PDBch splits with interface-cropped subgraphs."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.annotations import GOAnnotationParser

AA_STR = "ARNDCQEGHILKMFPSTWYV"  # Exact 20-AA one-hot order in build_graphs.py


def read_chains(path: Path):
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def extract_seq(x_slice: torch.Tensor) -> str:
    oh = x_slice[:, :20]
    sums = oh.sum(dim=1)
    idxs = oh.argmax(dim=1).numpy()
    return "".join(AA_STR[i] if sums[k] > 0.5 else "X" for k, i in enumerate(idxs))


def crop_interface_subgraph(g, cidx: int, max_nodes: int = 2000, max_edges: int = 60000):
    """Keep target chain + closest 1-hop and 2-hop inter-chain interface partner residues."""
    x, ei, ea, ci = g.x, g.edge_index, g.edge_attr, g.chain_idx
    n = int(x.shape[0])
    tgt_all = np.where(ci.numpy() == cidx)[0]
    if len(tgt_all) == 0:
        return None
    tgt_nodes = tgt_all[:max_nodes] if len(tgt_all) > max_nodes else tgt_all

    budget = max_nodes - len(tgt_nodes)
    selected = np.zeros(n, dtype=bool)
    selected[tgt_nodes] = True

    if budget > 0 and ei.shape[1] > 0:
        src, dst = ei[0].numpy(), ei[1].numpy()
        dist = ea[:, 0].numpy() if ea is not None and ea.shape[1] > 0 else np.ones(len(src), dtype=np.float32)

        for _ in range(2):
            if budget <= 0:
                break
            mask = selected[src] & (~selected[dst])
            if not mask.any():
                break
            p_nodes, p_dists = dst[mask], dist[mask]
            order = np.argsort(p_dists)
            p_sorted = p_nodes[order]
            _, first_idx = np.unique(p_sorted, return_index=True)
            add_nodes = p_sorted[np.sort(first_idx)][:budget]
            selected[add_nodes] = True
            budget -= len(add_nodes)

    keep_nodes = np.where(selected)[0]
    remap = np.full(n, -1, dtype=np.int64)
    remap[keep_nodes] = np.arange(len(keep_nodes), dtype=np.int64)

    rs, rd = remap[ei[0].numpy()], remap[ei[1].numpy()]
    em = (rs >= 0) & (rd >= 0)
    rs, rd, ea_sub = rs[em], rd[em], ea[em]

    if len(rs) > max_edges:
        top_idx = np.argpartition(ea_sub[:, 0].numpy(), max_edges)[:max_edges]
        rs, rd, ea_sub = rs[top_idx], rd[top_idx], ea_sub[top_idx]

    keep_t = torch.from_numpy(keep_nodes)
    uniq_ci, ci_local = torch.unique(ci[keep_t], sorted=True, return_inverse=True)
    pos = (uniq_ci == cidx).nonzero(as_tuple=True)[0]
    if len(pos) == 0:
        return None
    return (
        x[keep_t].contiguous(),
        torch.from_numpy(np.stack([rs, rd], axis=0)).long().contiguous(),
        ea_sub.contiguous(),
        ci_local.long().contiguous(),
        int(pos[0].item()),
        keep_t.int().contiguous(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs-dir", type=Path, default=Path("data/graphs"))
    ap.add_argument("--ann-dir", type=Path, default=Path("data/annotations"))
    ap.add_argument("--work-dir", type=Path, default=Path("data/pdbch_full"))
    ap.add_argument("--max-nodes", type=int, default=2000)
    ap.add_argument("--max-edges", type=int, default=60000)
    args = ap.parse_args()

    split_out = args.work_dir / "splits_pdbch_full"
    split_out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    tr_raw = read_chains(args.ann_dir / "nrPDB-GO_2019.06.18_train.txt")
    va_raw = read_chains(args.ann_dir / "nrPDB-GO_2019.06.18_valid.txt")
    te_raw = read_chains(args.ann_dir / "nrPDB-GO_2019.06.18_test.txt")
    print(f"Official PDBch sizes: train={len(tr_raw)}, valid={len(va_raw)}, test={len(te_raw)}", flush=True)

    parser = GOAnnotationParser(str(args.ann_dir / "nrPDB-GO_2019.06.18_annot.tsv"), min_count=0)
    ann_upper = {k.upper() for k in parser.annotations}

    def has_ann(c: str) -> bool:
        return c in parser.annotations or c.upper() in ann_upper

    needed_by_pdb = {}
    for c in tr_raw + va_raw + te_raw:
        parts = c.split("-")
        pdb = parts[0].upper()
        ch = "-".join(parts[1:]) if len(parts) > 1 else ""
        needed_by_pdb.setdefault(pdb, []).append((c, ch))

    direct_index, cropped_graphs, cropped_meta, pdb_orig_nodes, seqs = {}, {}, {}, {}, {}
    n_graphs = n_oversized = 0
    batches = sorted(args.graphs_dir.glob("graphs_batch_*.pt"))

    for bi, bf in enumerate(batches, 1):
        gs = torch.load(bf, map_location="cpu", weights_only=False)
        for gi, g in enumerate(gs):
            n_graphs += 1
            gid = getattr(g, "graph_id", getattr(g, "pdb_id", None))
            if not gid:
                continue
            pdb = gid.upper()
            n = int(g.num_nodes if g.num_nodes is not None else g.x.shape[0])
            pdb_orig_nodes[pdb] = n
            reqs = needed_by_pdb.get(pdb)
            if not reqs:
                continue
            e = int(g.edge_index.shape[1])
            cids = list(getattr(g, "chain_ids", []))
            cmap = {str(ch): idx for idx, ch in enumerate(cids)}
            cmap_u = {str(ch).upper(): idx for idx, ch in enumerate(cids)}
            oversized = n > args.max_nodes or e > args.max_edges
            if oversized:
                n_oversized += 1

            for full_c, ch in reqs:
                if not has_ann(full_c):
                    continue
                cidx = cmap.get(ch, cmap_u.get(ch.upper()))
                if cidx is None:
                    continue
                m = g.chain_idx == cidx
                if not m.any():
                    continue
                seqs[full_c] = extract_seq(g.x[m])
                if not oversized:
                    direct_index[full_c] = [pdb, int(cidx), bf.name, int(gi)]
                else:
                    sub = crop_interface_subgraph(g, cidx, args.max_nodes, args.max_edges)
                    if sub is not None:
                        cropped_graphs[full_c] = sub
                        cropped_meta[full_c] = [pdb, n]
        if bi % 50 == 0 or bi == len(batches):
            print(
                f"  Batch {bi}/{len(batches)} | direct={len(direct_index)} "
                f"cropped={len(cropped_graphs)} oversized={n_oversized} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    all_avail = set(direct_index) | set(cropped_graphs)
    te_matched = [c for c in te_raw if c in all_avail]
    te_pdbs = {c.split("-")[0].upper() for c in te_matched}

    tr_matched_all = [c for c in tr_raw if c in all_avail]
    va_matched_all = [c for c in va_raw if c in all_avail]
    tr_clean = [c for c in tr_matched_all if c.split("-")[0].upper() not in te_pdbs]
    va_clean = [c for c in va_matched_all if c.split("-")[0].upper() not in te_pdbs]

    assert len({c.split("-")[0].upper() for c in tr_clean} & te_pdbs) == 0, "Train/test PDB overlap!"
    assert len({c.split("-")[0].upper() for c in va_clean} & te_pdbs) == 0, "Val/test PDB overlap!"

    print(
        f"TRAIN: {len(tr_clean)}/{len(tr_raw)} (dropped {len(tr_matched_all)-len(tr_clean)} shared-PDB chains)\n"
        f"VALID: {len(va_clean)}/{len(va_raw)} (dropped {len(va_matched_all)-len(va_clean)} shared-PDB chains)\n"
        f"TEST : {len(te_matched)}/{len(te_raw)} (0% PDB overlap)",
        flush=True,
    )

    kept = set(tr_clean) | set(va_clean) | set(te_matched)
    (split_out / "train.txt").write_text("\n".join(tr_clean) + "\n")
    (split_out / "valid.txt").write_text("\n".join(va_clean) + "\n")
    (split_out / "test.txt").write_text("\n".join(te_matched) + "\n")
    (args.work_dir / "pdbch_full_direct_index.json").write_text(json.dumps(direct_index))
    (args.work_dir / "pdbch_full_cropped_meta.json").write_text(json.dumps(cropped_meta))
    (args.work_dir / "pdb_orig_nodes.json").write_text(json.dumps(pdb_orig_nodes))
    (args.work_dir / "pdbch_full_seqs.json").write_text(json.dumps({k: v for k, v in seqs.items() if k in kept}))
    torch.save(cropped_graphs, args.work_dir / "graphs_cropped_v10.pt")
    print(f"Done in {time.time()-t0:.1f}s -> {args.work_dir}", flush=True)


if __name__ == "__main__":
    main()
