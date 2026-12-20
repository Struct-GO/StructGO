"""Extract frozen ProtT5-XL target-chain mean embeddings (1024-D, fp16) using SentencePiece."""

import argparse
import json
import re
import time
from pathlib import Path

import sentencepiece as spm
import torch
from transformers import T5EncoderModel


def clean_seq(s: str) -> str:
    s = re.sub(r"[UZOB]", "X", s.upper().strip())
    return s if s else "X"


def find_spiece_model(model_name: str) -> Path:
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_name.replace('/', '--')}"
    matches = list(cache_dir.rglob("spiece.model"))
    if matches:
        return matches[0]
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=model_name, filename="spiece.model"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("data/pdbch_full"))
    ap.add_argument("--model-name", type=str, default="Rostlab/prot_t5_xl_half_uniref50-enc")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-win", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=1800)
    args = ap.parse_args()

    t0 = time.time()
    seqs = json.loads((args.work_dir / "pdbch_full_seqs.json").read_text())
    unique_map = {}
    for cid, s in seqs.items():
        unique_map.setdefault(clean_seq(s), []).append(cid)
    unique_seqs = sorted(unique_map.keys(), key=len)
    print(f"Loaded {len(seqs)} chains ({len(unique_seqs)} unique, max_len={len(unique_seqs[-1])})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = T5EncoderModel.from_pretrained(args.model_name, torch_dtype=torch.float16).to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=str(find_spiece_model(args.model_name)))
    eos_id, pad_id = sp.eos_id(), sp.pad_id()
    aa_map = {a: sp.encode(a, out_type=int)[0] for a in "ARNDCQEGHILKMFPSTWYVX"}

    @torch.no_grad()
    def encode_batch(seq_list):
        encoded = [[aa_map.get(c, aa_map["X"]) for c in s] + [eos_id] for s in seq_list]
        max_len = max(len(x) for x in encoded)
        ids = torch.full((len(encoded), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for i, seq_ids in enumerate(encoded):
            ids[i, :len(seq_ids)] = torch.tensor(seq_ids, dtype=torch.long)
            mask[i, :len(seq_ids)] = 1
        ids, mask = ids.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(input_ids=ids, attention_mask=mask).last_hidden_state
        return [out[i, :len(s)].float().mean(dim=0).half().cpu() for i, s in enumerate(seq_list)]

    @torch.no_grad()
    def encode_long(s: str) -> torch.Tensor:
        acc = torch.zeros(1024, dtype=torch.float32)
        cnt, pos, length = 0.0, 0, len(s)
        while pos < length:
            end = min(pos + args.max_win, length)
            sub = s[pos:end]
            acc += encode_batch([sub])[0].float() * len(sub)
            cnt += len(sub)
            if end == length:
                break
            pos += args.stride
        return (acc / max(cnt, 1.0)).half()

    normal = [s for s in unique_seqs if len(s) <= args.max_win]
    long_s = [s for s in unique_seqs if len(s) > args.max_win]
    uniq_embs, batch, max_b, done = {}, [], 0, 0
    t_enc = time.time()

    for s in normal:
        seq_len = len(s) + 1
        new_max = max(max_b, seq_len)
        if batch and (new_max * (len(batch) + 1) > args.max_tokens or len(batch) >= 128):
            for seq, emb in zip(batch, encode_batch(batch)):
                uniq_embs[seq] = emb
            done += len(batch)
            if done % 2000 < len(batch):
                dt = time.time() - t_enc
                print(f"  [ProtT5] {done}/{len(normal)} ({done/max(dt,1e-6):.1f}/s)", flush=True)
            batch, max_b = [], 0
        batch.append(s)
        max_b = max(max_b, seq_len)
    if batch:
        for seq, emb in zip(batch, encode_batch(batch)):
            uniq_embs[seq] = emb
        done += len(batch)

    for s in long_s:
        uniq_embs[s] = encode_long(s)

    chain_embs = {cid: uniq_embs[cs] for cs, cids in unique_map.items() for cid in cids}
    n_bad = sum(1 for v in chain_embs.values() if torch.isnan(v).any() or torch.isinf(v).any())
    assert n_bad == 0, f"Found {n_bad} NaN/Inf ProtT5 embeddings"

    out_path = args.work_dir / "pdbch_full_prott5_mean.pt"
    torch.save(chain_embs, out_path)
    print(f"Saved {out_path} ({len(chain_embs)} chains) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
