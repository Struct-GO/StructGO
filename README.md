# StructGO — Hierarchical Chain-Aware GNN for Protein Function Prediction

Multi-label Gene Ontology (GO) prediction across Molecular Function (**MF**, 489 terms), Biological Process (**BP**, 1,943 terms), and Cellular Component (**CC**, 320 terms) from multi-chain 3D protein contact graphs and frozen protein language models (**ESM2-650M** and **ProtT5-XL**).

## Key Contributions

- **Interface-cropped multi-chain complexes:** Rather than discarding partner subunits on oversized PDB assemblies (`>2,000` nodes or `>60,000` edges), `scripts/dualplm/build_full_pdbch.py` keeps the full target chain plus its closest 1-hop and 2-hop inter-chain contact residues.
- **Zero-complex-leakage `PDBch` evaluation:** Enforces zero 4-letter PDB complex overlap between train, validation, and test splits (`train=27,316`, `valid=3,031`, `test=2,867`), preventing subunits of the same crystal structure from crossing splits.
- **Stacked `DualConvBlock` + dual cross-attention (`StructGOMaxChain-DualPLM`):**
  - 4 stacked `GCN -> BN -> GELU -> 6-head GATv2(edge_attr) -> LN -> GELU -> Dropout + residual` blocks with JumpingKnowledge fusion.
  - **`MFResidueCrossAttention`:** 4 learnable functional-motif query vectors attending over target-chain residues for catalytic/binding-site sensitivity.
  - **`CCContextAttention`:** Target-chain cross-attention over partner subunits in multi-chain assemblies.
  - **Dual-pLM gated residual skip:** Per-ontology learned gates fusing mean-pooled frozen `ESM2-650M` (`1280-D`) and `ProtT5-XL` (`1024-D`) embeddings with structural features.
- **Hierarchy-aware training & interpretability:** Per-ontology masked Asymmetric Loss (`gamma_neg=1.0`), `GOHierarchyHingeLoss`, train-only PMI+SVD `HybridLabelEmbeddingHead`, exact DAG max-propagation (`0.00%` true-path violations), and post-hoc **Grad-CAM** alongside native attention weights.

## Model Variants & 8 GB GPU Footprint

| Variant | Backbone | Params | Worst-case VRAM (`bs=16`, 600 nodes/graph, 240k edges, `fp16`) |
| :--- | :--- | :---: | :---: |
| **`StructGO v13`** *(compact)* | `4× DualConvBlock` (`hidden=192`) + ESM2 | `2.28 M` | Fits 8 GB VRAM |
| **`StructGOMaxChain-DualPLM`** | `4× DualConvBlock` (`hidden=252`, JK `504`) + ESM2 + ProtT5 | `14.98 M` | **`3.26 GB`** (`grad_ckpt=False`) / **`2.13 GB`** (`grad_ckpt=True`) |

Verified benchmark data is stored in [`results/pdbch_full_structgo_dualplm/vram_proof.json`](results/pdbch_full_structgo_dualplm/vram_proof.json). Full 50-epoch training runs at `bs=16` with `2×` gradient accumulation reproduce effective `bs=32` within an 8 GB RTX 4060 budget.

## Benchmark Results

### 1. Zero-Complex-Leakage Official `PDBch` (`splits_pdbch_full`, `N_test = 2,867`, 0% PDB overlap)

All models below are trained and evaluated on the **exact same split**, with thresholds and blend weights selected strictly on `valid`. True-path violation rate (`TP-Viol`) is measured at `eps = 0.01`.

| Model | RAW $F_{\max}$ (MF / BP / CC) | PROP $F_{\max}$ (MF / BP / CC) | Macro-AUPR (MF / BP / CC) | Micro-AUPR (MF / BP / CC) | Norm $S_{\min}$ (↓) | Raw TP-Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `(ESM2+ProtT5)+MLP` (ovEMA) | `0.6495 / 0.4836 / 0.5505` | `0.6528 / 0.4922 / 0.5544` | `0.6325 / 0.3187 / 0.3805` | `0.6790 / 0.3669 / 0.4253` | `0.5598 / 0.7811 / 0.7296` | `1.23% / 1.34% / 1.20%` |
| `(ESM2+ProtT5)+MLP` (poEMA) | `0.6495 / 0.4834 / 0.5532` | `0.6528 / 0.4925 / 0.5571` | `0.6325 / 0.3184 / 0.3823` | `0.6790 / 0.3670 / 0.4293` | `0.5598 / 0.7813 / 0.7295` | `1.23% / 1.34% / 1.44%` |
| `Dual-pLM k-NN` (`k=10, tau=0.03`) | `0.6466 / 0.4979 / 0.5357` | `0.6466 / 0.4979 / 0.5357` | `0.5727 / 0.2843 / 0.2974` | `0.6057 / 0.3050 / 0.3486` | `0.5707 / 0.7743 / 0.7648` | `0.00% / 0.00% / 0.00%` |
| **`StructGO-DualPLM` (ovEMA)** | `0.6688 / 0.4931 / 0.5517` | `0.6729 / 0.5020 / 0.5574` | `0.6429 / 0.3276 / 0.3631` | `0.6826 / 0.3694 / 0.4218` | `0.5443 / 0.7768 / 0.7373` | **`0.39% / 0.65% / 0.44%`** |
| **`StructGO-DualPLM` (ovRAW)** | **`0.6689 / 0.4934 / 0.5527`** | **`0.6731 / 0.5019 / 0.5578`** | `0.6428 / 0.3278 / 0.3630` | `0.6826 / 0.3700 / 0.4223` | `0.5442 / 0.7762 / 0.7374` | **`0.39% / 0.65% / 0.44%`** |
| **`StructGO-DualPLM` (poEMA)** | `0.6687 / 0.4932 / 0.5539` | `0.6730 / 0.5019 / 0.5577` | `0.6429 / 0.3276 / 0.3637` | `0.6823 / 0.3694 / 0.4281` | `0.5441 / 0.7768 / 0.7344` | **`0.39% / 0.65% / 0.51%`** |
| `StructGO + MLP` (50/50) | `0.6758 / 0.5044 / 0.5646` | `0.6786 / 0.5101 /` **`0.5687`** | **`0.6585 / 0.3418 / 0.3879`** | **`0.6969 / 0.3868 / 0.4424`** | `0.5344 / 0.7649 / 0.7219` | `0.65% / 0.73% / 0.80%` |
| `StructGO + k-NN` (val-tuned) | `0.6790 / 0.5143 / 0.5570` | `0.6807 / 0.5166 / 0.5595` | `0.6428 / 0.3361 / 0.3572` | `0.6800 / 0.3819 / 0.4272` | `0.5364 / 0.7600 / 0.7362` | **`0.21% / 0.36% / 0.27%`** |
| **`3-Way Blend` (val-tuned)** | **`0.6812 / 0.5169 / 0.5657`** | **`0.6828 / 0.5190`** `/ 0.5675` | `0.6511 / 0.3416 / 0.3860` | `0.6881 / 0.3885 / 0.4447` | **`0.5327 / 0.7577 / 0.7225`** | **`0.22% / 0.31% / 0.69%`** |

After DAG max-propagation, `TP-Viol` is **`0.00% / 0.00% / 0.00%`** across all models. On the `valid` set (`<=95%` identity cutoff), `StructGO-DualPLM` achieves **`MF=0.8642 / BP=0.7745 / CC=0.8190`** (`3-Way Blend`: `0.8794 / 0.8164 / 0.8308`). Full raw JSONs live in [`results/`](results/).

### 2. Legacy Random-Split Audit (`v10 -> v12 -> v13`, `23,565 / 2,956 / 2,935`)

From [`results/legacy_v10_v12_v13_audit.json`](results/legacy_v10_v12_v13_audit.json) (PDB-level 80/10/10 random split, no sequence-identity filter):

| Version | RAW $F_{\max}$ (MF / BP / CC) | Macro-AUPR (MF / BP / CC) | Norm TrueIA $S_{\min}$ (↓) | Raw TP-Viol (`eps=0.01`) |
| :--- | :---: | :---: | :---: | :---: |
| `v10` (no ESM2) | `0.6424 / 0.5323 / 0.5670` | `0.5735 / 0.3551 / 0.3155` | `0.4832 / 0.6737 / 0.6305` | `0.41% / 0.51% / 0.20%` |
| `v12` (+ESM2 + DAG hinge) | `0.7807 / 0.6713 / 0.6582` | `0.7029 / 0.4198 / 0.4056` | `0.3374 / 0.5838 / 0.5508` | `0.27% / 0.41% / 0.14%` |
| `v13` (+Chain pool + CC attn) | `0.7895 / 0.6891 / 0.6692` | `0.7107 / 0.4355 / 0.3944` | `0.3219 / 0.5597 / 0.5446` | `0.18% / 0.37% / 0.08%` |

## Interpretability: Post-Hoc Grad-CAM & Native Attention

![Post-Hoc Grad-CAM and Native Attention Case Studies](figures/gradcam_case_studies.png)

Across 8 high-confidence multi-chain test complexes ([`results/pdbch_full_structgo_dualplm/gradcam/gradcam_results.json`](results/pdbch_full_structgo_dualplm/gradcam/gradcam_results.json)):
- **MF localization sparsity:** Mean top-10% residue Grad-CAM mass is **`0.536`** (up to `0.985` on `6GEJ-T` and `1.000` on `6CNN-A`).
- **Grad-CAM vs. `MFResidueCrossAttention`:** Strong positive correlation on proton/ion transporters (`2XOK-D`: `rho = +0.977`, `2XOK-G`: `rho = +0.798`).
- **CC inter-chain interface enrichment:** Clear enrichment on lumen complexes (`6GEJ-U`: `1.66x`, `6GEJ-T`: `1.24x`; `mean = 0.744x` across `n=7` multi-chain complexes including transmembrane pores).

## Repository Structure

```text
StructGO/
├── README.md
├── requirements.txt
├── docs/ARCHITECTURE.md
├── figures/
│   ├── gradcam_case_studies.png
│   └── v13/                          # Legacy v13 training & analysis figures (fig1–fig14)
├── results/
│   ├── pdbch_full_structgo_dualplm/  # final_comparison.json, history.json, vram_proof.json, gradcam/
│   ├── pdbch_full_dualplm_mlp/       # Controlled (ESM2+ProtT5)+MLP & k-NN baseline results
│   ├── pdbch_official_esm2/          # ESM2-only official PDBch runs & k-NN blends
│   ├── clean30_ablations/            # Loss ablations & clean30 PDB-level runs
│   └── legacy_v10_v12_v13_audit.json
├── scripts/
│   ├── build_graphs.py               # Build multi-chain PyG contact graphs from PDB/CIF
│   ├── extract_esm2_embeddings.py    # Legacy ESM2 extraction
│   ├── run_pipeline.py               # Legacy v13 training pipeline
│   └── dualplm/
│       ├── build_full_pdbch.py       # Interface-cropped zero-overlap PDBch splits
│       ├── extract_prott5.py         # Frozen ProtT5-XL (1024-D) extractor (SentencePiece)
│       ├── extract_missing_esm2.py   # Deduplicated ESM2-650M (1280-D) extractor & packer
│       ├── train_dualplm_mlp.py      # Controlled (ESM2+ProtT5)+MLP & k-NN baseline
│       ├── train_structgo_dualplm.py # Main StructGOMaxChain-DualPLM trainer + VRAM proof
│       ├── eval_final_blends.py      # Full CAFA evaluation & val-tuned blends
│       └── run_gradcam.py            # Post-hoc Grad-CAM & native attention analysis
└── src/
    ├── config.py
    ├── data/                         # GO annotations, GO-DAG hierarchy, multi-chain datasets
    ├── evaluation/
    │   └── cafa_metrics.py           # Exact IA weights, DAG max-propagation, Fmax, AUPR, Smin, TP-Viol
    ├── model/
    │   ├── building_blocks.py        # Legacy v13 primitives
    │   ├── protein_gnn.py            # Legacy v13 model
    │   └── structgo_dualplm.py       # StructGOMaxChainDualPLM + losses + VRAM benchmark
    └── training/                     # Legacy v13 trainers and losses
```

## Quick Start (Reproducing `StructGOMaxChain-DualPLM`)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place nrPDB-GO files in data/annotations/:
#    nrPDB-GO_2019.06.18_{annot.tsv,train.txt,valid.txt,test.txt}, go-basic.obo
#    and pre-built graphs in data/graphs/graphs_batch_*.pt (from scripts/build_graphs.py)

# 3. Build interface-cropped, zero-complex-leakage PDBch splits
python scripts/dualplm/build_full_pdbch.py

# 4. Extract frozen ProtT5-XL (1024-D) and missing ESM2-650M (1280-D) embeddings
python scripts/dualplm/extract_prott5.py
python scripts/dualplm/extract_missing_esm2.py

# 5. Train controlled (ESM2+ProtT5)+MLP and Dual-pLM k-NN baselines
python scripts/dualplm/train_dualplm_mlp.py

# 6. Verify worst-case 8 GB VRAM footprint, then train StructGOMaxChain-DualPLM
python scripts/dualplm/train_structgo_dualplm.py --smoke-only
python scripts/dualplm/train_structgo_dualplm.py --epochs 50 --batch-size 32

#    (For 8 GB GPUs, use --batch-size 16 --grad-ckpt)

# 7. Run full CAFA comparison & Post-Hoc Grad-CAM analysis
python scripts/dualplm/eval_final_blends.py
python scripts/dualplm/run_gradcam.py
```

All CLI scripts accept `--graphs-dir`, `--esm-dir`, `--ann-dir`, `--work-dir`, and `--out-dir` flags for custom paths.
