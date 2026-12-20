"""Extract missing ESM2-650M residue embeddings and pack direct/cropped mean-pool caches."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

AA_STR = "ARNDCQEGHILKMFPSTWYV"


def decode_seq(x_slice: torch.Tensor) -> str:
    oh = x_slice[:, :20]
    sums = oh.sum(dim=1)
    idxs = oh.argmax(dim=1).numpy()
    return "".join(AA_STR[i] if sums[k] > 0.5 else "X" for k, i in enumerate(idxs))


def safe_load_esm(esm_dir: Path, pdb: str):
    p = esm_dir / f"{pdb}.pt"
    if not p.exists():
        return None
    try:
        t = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(t, dict):
            for k in ("esm_emb", "embeddings", "emb", "x", "features"):
                if k in t and isinstance(t[k], torch.Tensor):
                    t = t[k]
                    break
        if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape[1] == 1280:
            return t
    except Exception:
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs-dir", type=Path, default=Path("data/graphs"))
    ap.add_argument("--esm-dir", type=Path, default=Path("data/esm2_embeddings"))
    ap.add_argument("--work-dir", type=Path, default=Path("data/pdbch_full"))
    ap.add_argument("--max-win", type=int, default=1022)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=12288)
    args = ap.parse_args()

    args.esm_dir.mkdir(parents=True, exist_ok=True)
    split_dir = args.work_dir / "splits_pdbch_full"
    t0 = time.time()

    all_kept = [
        line.strip()
        for fn in ("train.txt", "valid.txt", "test.txt")
        for line in (split_dir / fn).read_text().splitlines()
        if line.strip()
    ]
    direct_idx = json.loads((args.work_dir / "pdbch_full_direct_index.json").read_text())
    cropped_meta = json.loads((args.work_dir / "pdbch_full_cropped_meta.json").read_text())
    cropped_graphs = torch.load(args.work_dir / "graphs_cropped_v10.pt", map_location="cpu", weights_only=False)

    esm2_mean, esm2_cropped_all = {}, {}
    needed_direct, needed_cropped, unique_seqs = {}, {}, set()

    # Pass 1: Direct graphs
    by_batch = defaultdict(list)
    for cid in all_kept:
        if cid in direct_idx:
            pdb, cidx, bname, gi = direct_idx[cid]
            by_batch[bname].append((cid, pdb, cidx, gi))

    for bi, (bname, items) in enumerate(sorted(by_batch.items()), 1):
        gs = torch.load(args.graphs_dir / bname, map_location="cpu", weights_only=False)
        grouped = defaultdict(list)
        for cid, pdb, cidx, gi in items:
            grouped[(pdb, gi)].append((cid, cidx))
        for (pdb, gi), ch_list in grouped.items():
            g = gs[gi]
            n = int(g.x.shape[0])
            esm = safe_load_esm(args.esm_dir, pdb)
            if esm is not None and esm.shape[0] == n and not torch.isnan(esm).any():
                for cid, cidx in ch_list:
                    esm2_mean[cid] = esm[g.chain_idx == cidx].float().mean(dim=0).half().contiguous()
            else:
                ci_np = g.chain_idx.numpy()
                chains_info = []
                for k in sorted(np.unique(ci_np).tolist()):
                    idx_k = np.where(ci_np == k)[0]
                    s_k = decode_seq(g.x[torch.from_numpy(idx_k)])
                    chains_info.append((s_k, idx_k))
                    unique_seqs.add(s_k)
                needed_direct[pdb] = (n, chains_info, ch_list, g.chain_idx.clone())
        if bi % 60 == 0 or bi == len(by_batch):
            print(f"  [Direct] {bi}/{len(by_batch)} | miss_pdbs={len(needed_direct)} uniq={len(unique_seqs)}", flush=True)

    # Pass 2: Interface-cropped subgraphs
    for cid in all_kept:
        if cid not in cropped_meta:
            continue
        pdb, orig_n = cropped_meta[cid]
        x_sub, _, _, ci_local, tgt_cidx_local, orig_node_idx = cropped_graphs[cid]
        esm = safe_load_esm(args.esm_dir, pdb)
        if esm is not None and esm.shape[0] == orig_n and not torch.isnan(esm).any():
            esm_sub = esm[orig_node_idx.long()].half().contiguous()
            esm2_cropped_all[cid] = esm_sub
            esm2_mean[cid] = esm_sub[ci_local == tgt_cidx_local].float().mean(dim=0).half().contiguous()
        else:
            ci_np = ci_local.numpy()
            chains_info = []
            for k in sorted(np.unique(ci_np).tolist()):
                idx_k = np.where(ci_np == k)[0]
                s_k = decode_seq(x_sub[torch.from_numpy(idx_k)])
                chains_info.append((s_k, idx_k))
                unique_seqs.add(s_k)
            needed_cropped[cid] = (int(x_sub.shape[0]), chains_info, int(tgt_cidx_local), ci_local)

    # Pass 3: GPU extraction with deduplication and sliding-window fallback
    if unique_seqs:
        import esm as esm_lib
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, alphabet = esm_lib.pretrained.esm2_t33_650M_UR50D()
        batch_converter = alphabet.get_batch_converter()
        model = model.eval().half().to(device)
        seq_list = sorted(unique_seqs, key=len)
        normal = [s for s in seq_list if len(s) <= args.max_win]
        long_s = [s for s in seq_list if len(s) > args.max_win]
        seq_to_emb = {}

        @torch.no_grad()
        def run_batch(b):
            _, _, tokens = batch_converter([(str(i), s) for i, s in enumerate(b)])
            tokens = tokens.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                reps = model(tokens, repr_layers=[33], return_contacts=False)["representations"][33]
            for i, s in enumerate(b):
                seq_to_emb[s] = reps[i, 1:1 + len(s)].half().cpu().contiguous()

        @torch.no_grad()
        def run_long(s: str) -> torch.Tensor:
            length = len(s)
            acc = torch.zeros((length, 1280), dtype=torch.float32)
            cnt = torch.zeros((length, 1), dtype=torch.float32)
            pos = 0
            while pos < length:
                end = min(pos + args.max_win, length)
                sub = s[pos:end]
                _, _, tokens = batch_converter([("0", sub)])
                tokens = tokens.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    reps = model(tokens, repr_layers=[33], return_contacts=False)["representations"][33]
                acc[pos:end] += reps[0, 1:1 + len(sub)].float().cpu()
                cnt[pos:end] += 1.0
                if end == length:
                    break
                pos += args.stride
            return (acc / cnt.clamp_min(1.0)).half().contiguous()

        batch, max_b, done = [], 0, 0
        for s in normal:
            seq_len = len(s) + 2
            new_max = max(max_b, seq_len)
            if batch and (new_max * (len(batch) + 1) > args.max_tokens or len(batch) >= 64):
                run_batch(batch)
                done += len(batch)
                if done % 2000 < len(batch):
                    print(f"  [ESM2] {done}/{len(normal)} unique", flush=True)
                batch, max_b = [], 0
            batch.append(s)
            max_b = max(max_b, seq_len)
        if batch:
            run_batch(batch)
        for s in long_s:
            seq_to_emb[s] = run_long(s)

        for pdb, (n, chains_info, ch_list, ci) in needed_direct.items():
            full = torch.zeros((n, 1280), dtype=torch.float16)
            for s_k, idx_k in chains_info:
                full[torch.from_numpy(idx_k)] = seq_to_emb[s_k]
            torch.save(full, args.esm_dir / f"{pdb}.pt")
            for cid, cidx in ch_list:
                esm2_mean[cid] = full[ci == cidx].float().mean(dim=0).half().contiguous()

        for cid, (k_nodes, chains_info, tgt_cidx_local, ci_local) in needed_cropped.items():
            sub = torch.zeros((k_nodes, 1280), dtype=torch.float16)
            for s_k, idx_k in chains_info:
                sub[torch.from_numpy(idx_k)] = seq_to_emb[s_k]
            esm2_cropped_all[cid] = sub.contiguous()
            esm2_mean[cid] = sub[ci_local == tgt_cidx_local].float().mean(dim=0).half().contiguous()

    missing = [c for c in all_kept if c not in esm2_mean]
    n_bad = sum(1 for v in esm2_mean.values() if torch.isnan(v).any() or torch.isinf(v).any())
    assert not missing, f"Missing {len(missing)} ESM2 embeddings"
    assert n_bad == 0, f"Found {n_bad} NaN/Inf ESM2 embeddings"

    torch.save(esm2_mean, args.work_dir / "pdbch_full_esm2_mean.pt")
    torch.save(esm2_cropped_all, args.work_dir / "esm2_cropped_all.pt")
    print(f"Done in {time.time()-t0:.1f}s | {len(esm2_mean)} chains, {len(esm2_cropped_all)} cropped", flush=True)


if __name__ == "__main__":
    main()
