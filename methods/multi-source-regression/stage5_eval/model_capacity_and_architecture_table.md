# Stage 5 Five-Model Capacity, Architecture & Optimization Specification Table

> **Source Audit**: Derived directly from frozen training code `work/2026-12-23/stage5_modgnn/train_cmsirnadb_modgnn_protocol.py` (lines 781–996, zero GPU outputs inspected; 100% blinded).  
> **Compliance**: Satisfies `PRE_UNBLINDING_SAP_20261224.md` §9 disclosure requirements (tensor construction, masks, residual pathways, nominal vs. active parameters, effective receptive fields, readout, tuning/stopping budget, and optimizer hyperparameters).

## 1. Five-Model Capacity & Architecture Comparison

| Model ID (SAP ID) | Input Tensor & Masking | Depth & Hidden Dim | Nominal Trainable Params | Active Trainable Params | Masked / Zero-Grad Params | Effective Receptive Field (Pre-Readout) | Readout & Dose Conditioning |
|---|---|---|---:|---:|---:|---|---|
| `B3_MLP_SeqMod` (`B3`) | 72-d summary tabular vector (`28` dose+seq+dinuc + `44` coarse-region 2'-sugar/PS/VP/conj fractions); fold-standardized on `tr_idx` | 3 Linear layers (`72→128→64→1`), 2 LayerNorm, GELU, Dropout `0.15 / 0.10` | **18,049** | **18,049** | 0 | Global hand-crafted summary (4 coarse strand regions + dinucleotides; no per-position spatial kernel) | Direct MLP head; `log_dose` & `log_dose²` concatenated inside 72-d input |
| `B4_Pos1D_SeqMod` (`B4`) | `[50, 22]` per-position nucleotide+chemistry tensor (`25` AS + `25` SS, binary node `mask`); **0 graph edges** | `in_proj(22→64)` + **3 residual 1D-CNN layers** (`Conv1d(64,64,k=3,pad=1)`, applied independently per strand) + 3 LayerNorm + FiLM + 2-layer head (`130→64→1`) | **56,194** | **56,194** | 0 | **7-nt intra-strand local window (±3 nt per strand)**; **0 cross-strand reach** before global pooling | Global softmax attention pooling (`attn_gate`) + masked mean pooling across all valid nodes; FiLM (`dose` 2-d → `γ,β` with `0.2·tanh(γ)` modulation on `g_attn`) + `[g_attn, g_mean, dose]` → `head` |
| `M2_ModGNN_NoMod` (`M2`) | Identical `[50, 22]` tensor with **channels `[5:16]` (11 chemistry dims) zeroed** + 4-rel duplex adjacency with **rel 1 (`PS`) merged into rel 0 (`PO`) and rel 1 zeroed** | `in_proj(22→64)` + **3 residual R-GCN layers** (`self_lin` + 4 `rel_lin(64,64,bias=False)`) + 3 LayerNorm + FiLM + 2-layer head | **80,770** | **67,778** | **12,992** (`704` in `in_proj[0]` mod cols + `12,288` in `rel_lin[*][1]`) | **3-hop duplex neighborhood** (up to ±3 nt same-strand + ±2 nt opposite-strand around antiparallel pair, max 12 duplex nt/node) | Identical to `B4_Pos1D_SeqMod` (`attn_gate` + masked mean + FiLM dose + `head`) |
| `M3_ModGNN_NoCrossEdge` (`M3`) | Identical `[50, 22]` tensor (all 22 dims active) + duplex adjacency with **cross-strand rel 2 (`WC`) & rel 3 (`Wobble/Mismatch`) zeroed** (`PO`/`PS` backbone edges only) | Identical `RelationalModGNN` class (`hidden=64`, `layers=3`, `zero_cross_edges=True`) | **80,770** | **56,194** | **24,576** (`2×3×64×64` in `rel_lin[*][2..3]`) | **7-nt intra-strand local window (±3 hops along backbone)**; **0 cross-strand reach** before global pooling | Identical to `B4_Pos1D_SeqMod` (`attn_gate` + masked mean + FiLM dose + `head`) |
| `M1_ModGNN_Full` (`M1`) | Identical `[50, 22]` tensor (all 22 dims active) + **all 4 row-normalized relation matrices** (`0: PO`, `1: PS`, `2: WC`, `3: Wobble/Mismatch`) | Identical `RelationalModGNN` class (`hidden=64`, `layers=3`, all 4 relations active) | **80,770** | **80,770** | 0 | **3-hop duplex neighborhood** (up to ±3 nt same-strand + ±2 nt opposite-strand via antiparallel `WC`/`Wobble/Mismatch` edges) | Identical to `B4_Pos1D_SeqMod` (`attn_gate` + masked mean + FiLM dose + `head`) |

> **Key Architectural Audit Notes (SAP §3 & §9)**:
> 1. **Exact Active-Parameter Parity (`B4` vs. `M3`)**: `B4_Pos1D_SeqMod` and `M3_ModGNN_NoCrossEdge` share **literally identical active trainable parameter counts (`56,194` == `56,194`)**, identical input projection, identical FiLM/readout heads, and identical 7-nt intra-strand receptive fields. They differ solely in **directional chemistry-agnostic `Conv1d(k=3)`** vs. **symmetric degree-normalized chemistry-typed (`PO`/`PS`) backbone message passing**.
> 2. **Exact Capacity Delta (`M1` vs. `M3` / `B4`)**: Enabling cross-strand base-pairing edges (`M3 → M1`) activates exactly **+24,576** relational weights (`2 relations × 3 layers × 64 × 64`, `bias=False`) and expands the 3-hop receptive field across the antiparallel duplex. Per SAP §3, any `M1 − M3` or `M1 − B4` difference is interpreted as a system contrast incorporating both cross-strand reach and these +24,576 relational parameters.
> 3. **Masked Parameter Behavior Under AdamW**: In `M2` and `M3`, masked input slices (`xg[:,:,5:16]=0`) and zeroed relation matrices (`adj[:,r]=0`) produce strictly zero data gradients (`∂L/∂w = 0`); under `AdamW(weight_decay=1e-3)` those inactive weights decay toward zero without altering any forward activation.

## 2. Exact Layer-by-Layer Parameter Accounting

| Component | `B3_MLP_SeqMod` | `B4_Pos1D_SeqMod` | `RelationalModGNN` (`M1` / `M2` / `M3` nominal) |
|---|---:|---:|---:|
| Input projection + LayerNorm | `72×128+128 + 256` = 9,600 | `22×64+64 + 128` = 1,600 | `22×64+64 + 128` = 1,600 |
| Spatial / Graph trunk (3 layers) | `128×64+64 + 128` = 8,384 | `3 × (64×64×3 + 64)` = 37,056 | `self_lin`: `3×(64×64+64)` = 12,480; `rel_lin`: `4×3×(64×64)` = 49,152 |
| Trunk LayerNorms (3 layers) | — | `3 × 128` = 384 | `3 × 128` = 384 |
| Attention pooling gate (`64→1`) | — | 65 | 65 |
| FiLM dose network (`2→64→128`) | — | `(2×64+64) + (64×128+128)` = 8,512 | 8,512 |
| Prediction head (`130→64→1` + LN) | `64×1+1` = 65 | `(130×64+64) + 128 + 65` = 8,577 | 8,577 |
| **Total Nominal Parameters** | **18,049** | **56,194** | **80,770** |

## 3. Shared Training, Optimization & Early-Stopping Budget (Identical Across All 5 Models)

| Hyperparameter / Rule | Locked Value in `train_cmsirnadb_modgnn_protocol.py` |
|---|---|
| Target scaling & loss | `y_scaled = y / 100.0`; `SmoothL1Loss(beta=0.08)` (Huber threshold = 8.0 pp); predictions rescaled `× 100.0`, no post-hoc clipping |
| Optimizer & LR schedule | `AdamW(lr=1.5e-3, weight_decay=1e-3)` + `CosineAnnealingLR(T_max=40)` |
| Gradient clipping & dropout | `clip_grad_norm_(max_norm=2.0)`; trunk dropout `0.10`, head dropout `0.15` |
| Epochs & batch size | `epochs = 40`, `batch_size = 256` (full-batch eval on VRAM-resident tensors) |
| Fresh prime seeds (9 runs) | `101, 103, 107, 109, 113, 127, 131, 137, 139` (`torch.manual_seed`, `np.random.seed`, `torch.cuda.manual_seed_all`) |
| Inner validation & early stopping | 15% of `tr_idx` **15-mer clusters** (`random.Random(seed * 1009 + fold * 37)`), strictly 0 exact & 0 shared 15-mer overlap with `in_tr` and outer `te_idx`; checkpoint selected solely by minimum inner validation MAE (`v_mae`); outer `ho_mae` logged only (never used for selection) |
| Feature standardization scope | `tab_mu/sd` and `dose_mu/sd` computed on outer fold development pool `tr_idx` (`in_tr ∪ in_val`, strictly disjoint from outer `te_idx`; logged in SAP §15 `fit_scope_checks`) |
| Scheduled compute budget | `2 tracks × 5 folds × 9 seeds × 5 models = 450` neural jobs (135 Track 1 confirmatory cells across `M1`, `B4`, `M3`) |
