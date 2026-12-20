"""StructGOMaxChain-DualPLM: chain-aware dual-pLM GNN with motif/context cross-attention."""

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import (
    BatchNorm,
    GATv2Conv,
    GCNConv,
    LayerNorm,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import softmax as pyg_softmax


class DualConvBlock(nn.Module):
    """Cascaded GCN (topology) -> multi-head GATv2 (edge-aware attention) with residual."""

    def __init__(self, dim: int, heads: int = 6, edge_dim: int = 5, dropout: float = 0.25):
        super().__init__()
        self.gcn = GCNConv(dim, dim)
        self.bn = BatchNorm(dim)
        self.gat = GATv2Conv(
            dim,
            dim // heads,
            heads=heads,
            dropout=dropout,
            add_self_loops=True,
            edge_dim=edge_dim,
        )
        self.ln = LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn(self.gcn(x, edge_index)))
        h = F.gelu(self.ln(self.gat(h, edge_index, edge_attr=edge_attr)))
        return self.drop(h) + x


class ESM2GatedFusion(nn.Module):
    """Per-residue gated fusion between handcrafted structural features and ESM2 embeddings."""

    def __init__(self, esm_dim: int, hidden_dim: int, dropout: float = 0.25):
        super().__init__()
        self.esm_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.esm_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, handcraft: torch.Tensor, esm_emb: torch.Tensor) -> torch.Tensor:
        esm_h = self.esm_proj(esm_emb)
        gate = self.gate_net(torch.cat([handcraft, esm_h], dim=-1))
        scale = self.esm_scale.clamp(0.01, 1.0)
        return gate * (esm_h * scale) + (1.0 - gate) * handcraft


class ChainAttentionPool(nn.Module):
    """Gated attention pooling of residues within each chain of a multi-chain complex."""

    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
        self.gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, x: torch.Tensor, chain_batch: torch.Tensor):
        a = pyg_softmax(self.attn(x), chain_batch)
        g = self.gate(x)
        return global_add_pool(a * g * x, chain_batch), a.squeeze(-1)


class MFResidueCrossAttention(nn.Module):
    """Learnable motif query vectors attending over target-chain residues for MF prediction."""

    def __init__(self, dim: int, num_queries: int = 4, dropout: float = 0.15):
        super().__init__()
        self.num_queries = num_queries
        self.dim = dim
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Sequential(
            nn.Linear(dim * num_queries, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, h_target: torch.Tensor, target_batch: torch.Tensor, batch_size: int, return_attn: bool = False):
        k = self.k_proj(h_target)
        v = self.v_proj(h_target)
        scores = torch.matmul(k, self.queries.T) / math.sqrt(self.dim)
        attn = pyg_softmax(scores, target_batch, num_nodes=batch_size)
        outs = [global_add_pool(attn[:, q:q + 1] * v, target_batch, size=batch_size) for q in range(self.num_queries)]
        ctx = self.out_proj(torch.cat(outs, dim=-1))
        if return_attn:
            return ctx, attn
        return ctx


class CCContextAttention(nn.Module):
    """Cross-attention from target-chain representation over all subunits in the complex."""

    def __init__(self, query_dim: int, chain_dim: int):
        super().__init__()
        self.query_proj = nn.Linear(query_dim, chain_dim)
        self.key_proj = nn.Linear(chain_dim, chain_dim)
        self.value_proj = nn.Linear(chain_dim, chain_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(chain_dim, chain_dim),
            nn.LayerNorm(chain_dim),
            nn.GELU(),
        )

    def forward(
        self,
        target_chain_emb: torch.Tensor,
        all_chain_embs: torch.Tensor,
        chain_to_graph: torch.Tensor,
        batch_size: int,
        return_attn: bool = False,
    ):
        q = self.query_proj(target_chain_emb[chain_to_graph])
        k = self.key_proj(all_chain_embs)
        v = self.value_proj(all_chain_embs)
        score = (q * k).sum(dim=-1, keepdim=True) / math.sqrt(k.size(-1))
        attn = pyg_softmax(score, chain_to_graph, num_nodes=batch_size)
        ctx = self.out_proj(global_add_pool(attn * v, chain_to_graph, size=batch_size))
        if return_attn:
            return ctx, attn.squeeze(-1)
        return ctx


class HybridLabelEmbeddingHead(nn.Module):
    """Fuses train-only PMI+SVD cosine label-embedding logits with a residual linear head."""

    def __init__(
        self,
        in_dim: int,
        n_labels: int,
        emb_dim: int = 256,
        init_emb: Optional[np.ndarray] = None,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        if init_emb is not None and init_emb.shape == (n_labels, emb_dim):
            self.label_emb = nn.Parameter(torch.from_numpy(init_emb.astype(np.float32)))
        else:
            self.label_emb = nn.Parameter(torch.randn(n_labels, emb_dim) * 0.02)
        self.label_bias = nn.Parameter(torch.zeros(n_labels))
        self.temp = nn.Parameter(torch.tensor(0.07))
        self.lin = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, n_labels))
        self.mix = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = F.normalize(self.proj(x), dim=-1)
        l = F.normalize(self.label_emb, dim=-1)
        temp = self.temp.abs().clamp(min=0.02)
        cos_logits = torch.matmul(p, l.T) / temp + self.label_bias
        w = torch.sigmoid(self.mix)
        return w * cos_logits + (1.0 - w) * self.lin(x)


class StructGOMaxChainDualPLM(nn.Module):
    """Hierarchical chain-aware GNN with dual-pLM gated skip and motif/context attention."""

    def __init__(
        self,
        node_dim: int = 40,
        edge_dim: int = 5,
        hidden: int = 252,
        heads: int = 6,
        layers: int = 4,
        chain_emb_dim: int = 8,
        max_chains: int = 64,
        esm_dim: int = 1280,
        pt5_dim: int = 1024,
        n_mf: int = 489,
        n_bp: int = 1943,
        n_cc: int = 320,
        svd_mf: Optional[np.ndarray] = None,
        svd_bp: Optional[np.ndarray] = None,
        svd_cc: Optional[np.ndarray] = None,
        dropout: float = 0.25,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        assert hidden % heads == 0, f"hidden={hidden} must be divisible by heads={heads}"
        self.hidden = hidden
        self.jk_dim = hidden * 2
        self.grad_ckpt = grad_ckpt
        self.max_chains = max_chains

        self.chain_emb = nn.Embedding(max_chains, chain_emb_dim)
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim + chain_emb_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.esm_fusion = ESM2GatedFusion(esm_dim, hidden, dropout=dropout)

        self.blocks = nn.ModuleList(
            [DualConvBlock(hidden, heads=heads, edge_dim=edge_dim, dropout=dropout) for _ in range(layers)]
        )
        self.jk_proj = nn.Sequential(
            nn.Linear(hidden * layers, self.jk_dim),
            nn.LayerNorm(self.jk_dim),
            nn.GELU(),
        )

        # Branch 1: Target-chain local representation (MF motif cross-attn + mean/max pool)
        self.mf_motif_attn = MFResidueCrossAttention(self.jk_dim, num_queries=4, dropout=dropout)
        self.tgt_pool_proj = nn.Sequential(
            nn.Linear(self.jk_dim * 2, self.jk_dim),
            nn.LayerNorm(self.jk_dim),
            nn.GELU(),
        )

        # Branch 2: Multi-chain interface context
        self.chain_pool = ChainAttentionPool(self.jk_dim)
        self.cc_ctx_attn = CCContextAttention(self.jk_dim, self.jk_dim)

        # Branch 3: Dual-pLM gated residual skip
        self.ln_esm_g = nn.LayerNorm(esm_dim)
        self.ln_pt5_g = nn.LayerNorm(pt5_dim)
        self.plm_skip = nn.Sequential(
            nn.Linear(esm_dim + pt5_dim, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(768, self.jk_dim),
            nn.LayerNorm(self.jk_dim),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.gate_mf = nn.Linear(self.jk_dim * 2, self.jk_dim)
        self.gate_bp = nn.Linear(self.jk_dim * 2, self.jk_dim)
        self.gate_cc = nn.Linear(self.jk_dim * 2, self.jk_dim)

        self.head_mf = HybridLabelEmbeddingHead(self.jk_dim * 3, n_mf, emb_dim=256, init_emb=svd_mf, dropout=0.25)
        self.head_bp = HybridLabelEmbeddingHead(self.jk_dim * 3, n_bp, emb_dim=256, init_emb=svd_bp, dropout=0.25)
        self.head_cc = HybridLabelEmbeddingHead(self.jk_dim * 3, n_cc, emb_dim=256, init_emb=svd_cc, dropout=0.25)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        chain_idx: torch.Tensor,
        target_mask: torch.Tensor,
        esm_node: torch.Tensor,
        esm_mean: torch.Tensor,
        pt5_mean: torch.Tensor,
        return_extras: bool = False,
    ):
        batch_size = int(esm_mean.size(0))
        c_feat = self.chain_emb(chain_idx.clamp(0, self.max_chains - 1))
        h = self.node_enc(torch.cat([x, c_feat], dim=-1))
        h = self.esm_fusion(h, esm_node)

        layer_outs = []
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                h = grad_checkpoint(blk, h, edge_index, edge_attr, use_reentrant=False)
            else:
                h = blk(h, edge_index, edge_attr)
            layer_outs.append(h)

        h_out = self.jk_proj(torch.cat(layer_outs, dim=-1))

        # Branch 1: Target chain
        tgt_idx = target_mask.nonzero(as_tuple=True)[0]
        h_tgt = h_out[tgt_idx]
        b_tgt = batch[tgt_idx]
        tgt_pool = self.tgt_pool_proj(
            torch.cat(
                [global_mean_pool(h_tgt, b_tgt, size=batch_size), global_max_pool(h_tgt, b_tgt, size=batch_size)],
                dim=-1,
            )
        )
        if return_extras:
            mf_motif, mf_attn = self.mf_motif_attn(h_tgt, b_tgt, batch_size, return_attn=True)
        else:
            mf_motif = self.mf_motif_attn(h_tgt, b_tgt, batch_size, return_attn=False)
            mf_attn = None

        # Branch 2: Complex subunit context
        uniq_keys, global_chain_id = torch.unique(batch * 10000 + chain_idx, sorted=True, return_inverse=True)
        chain_to_graph = torch.div(uniq_keys, 10000, rounding_mode="floor")
        all_chain_embs, res_chain_attn = self.chain_pool(h_out, global_chain_id)
        if return_extras:
            cc_ctx, cc_attn = self.cc_ctx_attn(tgt_pool, all_chain_embs, chain_to_graph, batch_size, return_attn=True)
        else:
            cc_ctx = self.cc_ctx_attn(tgt_pool, all_chain_embs, chain_to_graph, batch_size, return_attn=False)
            cc_attn = None

        # Branch 3: Dual-pLM gated residual skip
        plm_h = self.plm_skip(torch.cat([self.ln_esm_g(esm_mean), self.ln_pt5_g(pt5_mean)], dim=-1))
        gm = torch.sigmoid(self.gate_mf(torch.cat([tgt_pool, plm_h], dim=-1)))
        gb = torch.sigmoid(self.gate_bp(torch.cat([tgt_pool, plm_h], dim=-1)))
        gc = torch.sigmoid(self.gate_cc(torch.cat([tgt_pool, plm_h], dim=-1)))

        lm = self.head_mf(torch.cat([tgt_pool, mf_motif, gm * plm_h + (1.0 - gm) * tgt_pool], dim=-1))
        lb = self.head_bp(torch.cat([tgt_pool, cc_ctx, gb * plm_h + (1.0 - gb) * tgt_pool], dim=-1))
        lc = self.head_cc(torch.cat([tgt_pool, cc_ctx, gc * plm_h + (1.0 - gc) * tgt_pool], dim=-1))

        if return_extras:
            return lm, lb, lc, {
                "h_out": h_out,
                "tgt_idx": tgt_idx,
                "mf_attn": mf_attn,
                "cc_attn": cc_attn,
                "chain_to_graph": chain_to_graph,
                "res_chain_attn": res_chain_attn,
                "uniq_keys": uniq_keys,
            }
        return lm, lb, lc


class MaskedASL(nn.Module):
    """Per-ontology masked Asymmetric Loss ignoring unannotated zero-rows."""

    def __init__(self, gamma_neg: float = 1.0, gamma_pos: float = 0.0):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, row_mask: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos
        loss = targets * torch.log(xs_pos.clamp(min=1e-7)) + (1.0 - targets) * torch.log(xs_neg.clamp(min=1e-7))
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = xs_pos * targets + xs_neg * (1.0 - targets)
            g = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            loss = loss * torch.pow((1.0 - pt).clamp(min=1e-7), g)
        per_row = -loss.mean(dim=1)
        return (per_row * row_mask).sum() / row_mask.sum().clamp(min=1.0)


class GOHierarchyHingeLoss(nn.Module):
    """Penalizes true-path violations ReLU(p(child) - p(parent)) across direct DAG edges."""

    def __init__(self, child_idx: List[int], parent_idx: List[int]):
        super().__init__()
        self.register_buffer("c_idx", torch.tensor(child_idx, dtype=torch.long))
        self.register_buffer("p_idx", torch.tensor(parent_idx, dtype=torch.long))

    def forward(self, logits: torch.Tensor, row_mask: torch.Tensor) -> torch.Tensor:
        if self.c_idx.numel() == 0:
            return logits.new_tensor(0.0)
        p = torch.sigmoid(logits)
        per_row = F.relu(p[:, self.c_idx] - p[:, self.p_idx]).mean(dim=1)
        return (per_row * row_mask).sum() / row_mask.sum().clamp(min=1.0)


def compute_svd_emb(y_train: np.ndarray, dim: int = 256) -> np.ndarray:
    """Compute train-only co-occurrence PMI + truncated SVD label embeddings."""
    pos = y_train.astype(np.float32)
    n_samples = max(pos.shape[0], 1)
    freq = pos.sum(axis=0) + 1e-6
    co = pos.T @ pos
    pmi = np.log((co * n_samples) / (freq[:, None] * freq[None, :] + 1e-6) + 1.0).astype(np.float32)
    np.fill_diagonal(pmi, 0.0)
    k = min(dim, pmi.shape[0] - 1)
    u, s, _ = np.linalg.svd(pmi, full_matrices=False)
    emb = (u[:, :k] * np.sqrt(np.maximum(s[:k], 0.0))[None, :]).astype(np.float32)
    if k < dim:
        emb = np.concatenate([emb, np.zeros((pmi.shape[0], dim - k), dtype=np.float32)], axis=1)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)


def compute_vram_proof(model_cfg: Dict, device: torch.device) -> Dict[str, dict]:
    """Benchmark peak VRAM for bs=16, 600 nodes/graph, 240k edges, fp16."""
    results: Dict[str, dict] = {}
    for ckpt_flag in (False, True):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = StructGOMaxChainDualPLM(**model_cfg, grad_ckpt=ckpt_flag).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        bs, n_per, e_per = 16, 600, 15000
        n_total = bs * n_per
        x = torch.randn(n_total, 40, device=device)
        batch = torch.arange(bs, device=device).repeat_interleave(n_per)
        chain_idx = torch.zeros(n_total, dtype=torch.long, device=device)
        target_mask = torch.ones(n_total, dtype=torch.bool, device=device)
        srcs = [torch.randint(0, n_per, (e_per,), device=device) + b * n_per for b in range(bs)]
        dsts = [torch.randint(0, n_per, (e_per,), device=device) + b * n_per for b in range(bs)]
        ei = torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0)
        ea = torch.randn(ei.size(1), 5, device=device)
        esm_n = torch.randn(n_total, 1280, device=device)
        esm_m = torch.randn(bs, 1280, device=device)
        pt5_m = torch.randn(bs, 1024, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            lm, lb, lc = m(x, ei, ea, batch, chain_idx, target_mask, esm_n, esm_m, pt5_m)
            loss = lm.pow(2).mean() + lb.pow(2).mean() + lc.pow(2).mean()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        alloc = torch.cuda.max_memory_allocated() / 1e9
        resv = torch.cuda.max_memory_reserved() / 1e9
        results[f"grad_ckpt_{ckpt_flag}"] = {
            "alloc_gb": round(alloc, 3),
            "reserved_gb": round(resv, 3),
            "fits_8gb": resv < 7.8,
        }
        del m, opt, x, ei, ea, esm_n, esm_m, pt5_m, lm, lb, lc, loss
        torch.cuda.empty_cache()
    return results
