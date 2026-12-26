# Neural Ablation Models & External Transfer Runners (`stage5_top_tier/`)

This directory contains the complete, self-contained PyTorch definitions, feature builders, training protocols, and zero-shot `siRBench` transfer runners for all five capacity-controlled models in Table 1 of the manuscript.

## 1. Five Reusable Model Architectures

All five architectures are defined in `train_cmsirnadb_modgnn_protocol.py` and `run_top_tier_4080_extensions.py` (`build_torch_models_and_tensors`) and share identical optimization (`SmoothL1Loss(beta=0.08)`, `AdamW(lr=1.5e-3, weight_decay=1e-3)`, 40 epochs, cosine schedule, batch size 256):

| SAP ID | PyTorch Class | Active Params | Input / Receptive Field | Role |
|---|---|---:|---|---|
| `B3_MLP_SeqMod` | `MLPSeqMod` | 18,049 | 72-d global summary | Tabular MLP baseline |
| `B4_Pos1D_SeqMod` | `Pos1DSeqMod` | 56,194 | `[50, 22]` tensor, 7 nt single-strand | 1D CNN sequence+mod baseline |
| `M3_ModGNN_NoCrossEdge` | `RelationalModGNN(zero_cross_edges=True)` | 56,194 | `[50, 22]` + backbone edges, 7 nt | Capacity- & reach-matched to `B4` |
| `M2_ModGNN_NoMod` | `RelationalModGNN(zero_mods=True)` | 67,778 | `[50, 22]` (mods masked) + 3-hop duplex | Node-modification-masked R-GCN |
| `M1_ModGNN_Full` | `RelationalModGNN()` | 80,770 | `[50, 22]` + all 4 relations, 3-hop duplex | Full relational duplex GNN |

## 2. Public Input Data (Zero Private Dependencies)

1. **`CMsiRNAdb` TSVs** (`--cache-dir`): place public `CMsiRNA_data_update.tsv` (and `patent_dataset_PNPLA3.tsv`) in a local folder.
2. **Authoritative Zenodo v4 `siRBench`** (`--sirbench-csv`): `corrected-v1/records_features.csv` ($N = 4{,}098$) from `doi:10.5281/zenodo.23457018`.

## 3. Reproduction & Reuse Commands

### A. Gate 3 Locked 450-Run Grid (2 Tracks × 5 Models × 5 Folds × 9 Prime Seeds)
```bash
python3 methods/multi-source-regression/stage5_top_tier/train_cmsirnadb_modgnn_protocol.py \
  --cache-dir /path/to/cmsirnadb_tsv_dir \
  --run-dir /path/to/gate3_runs
```

### B. Extension A (270-Fit Neural 3-Arm Audit) & Extension B (135-Fit SAP §12 `siRBench` Transfer)
```bash
python3 methods/multi-source-regression/stage5_top_tier/run_top_tier_4080_extensions.py \
  --stage5-script methods/multi-source-regression/stage5_top_tier/train_cmsirnadb_modgnn_protocol.py \
  --cache-dir /path/to/cmsirnadb_tsv_dir \
  --existing-run-dir /path/to/gate3_runs \
  --sirbench-csv /path/to/records_features.csv \
  --out-dir /path/to/ext_outputs \
  --run-ext-a --run-ext-b
```

### C. Unified 5-Model `siRBench` Replay & Grouped Paired Uncertainty (Recommended)
Trains (or resumes) all 225 Track 1 checkpoints (`M2`, `M1`, `B4`, `B3`, `M3`), scores them with the exact `sap_evaluator.transfer.fit_l1_affine` solver (no approximate fallback), archives per-row prediction vectors + 15-mer component IDs + calibration folds, and computes paired 15-mer-component bootstrap CIs (`M2-M1`, `M2-B3`, `M2-B4`) plus 11-stratum leave-one-source-out sensitivity:
```bash
python3 methods/multi-source-regression/stage5_top_tier/run_ext_b_all5_unified_replay.py \
  --cache-dir /path/to/cmsirnadb_tsv_dir \
  --sirbench-csv /path/to/records_features.csv
```

### D. Standalone Post Hoc Exploratory `B3` & `M3` Runners (Outside SAP §12)
Both scripts auto-select `cuda:0`, Apple Silicon `mps`, or `cpu`, save isolated resumable checkpoints in the system temp directory, verify Benchmark A zero-tuning fidelity, and write their JSON outputs into `stage5_eval/v120_out/`:

```bash
# B3_MLP_SeqMod (45 fits -> stage5_eval/v120_out/ext_b_b3_exploratory.json)
python3 methods/multi-source-regression/stage5_top_tier/run_ext_b_b3_exploratory.py \
  --cache-dir /path/to/cmsirnadb_tsv_dir \
  --sirbench-csv /path/to/records_features.csv

# M3_ModGNN_NoCrossEdge (45 fits -> stage5_eval/v120_out/ext_b_m3_exploratory.json)
python3 methods/multi-source-regression/stage5_top_tier/run_ext_b_m3_exploratory.py \
  --cache-dir /path/to/cmsirnadb_tsv_dir \
  --sirbench-csv /path/to/records_features.csv
```
