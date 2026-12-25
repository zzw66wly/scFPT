# scFPT: Factorized Population Transport for Single-Cell Perturbation Prediction

Official implementation of **scFPT** (*Single-Cell Factorized Population Transport*), a one-step population-transport framework that decomposes zero-inflated single-cell perturbation prediction into three decoupled statistical factors:

1. **Factor 1 — Gradient-Isolated Trans/Cis Mean Branch (`scfpt/model.py`)**: Fuses frozen primary perturbation embeddings (ESM-2 protein-sequence embeddings for genes or pretrained drug embeddings for chemical compounds) with zero-initialized GenePT literature embeddings, predicts global co-expression shifts over a training-set SVD basis ($U_{128}$) alongside a parallel `CisHead` self-effect bypass, and decomposes combinatorial perturbations (double-gene / two-drug) into additive single-perturbation shifts plus a symmetric, gene-wise sparse synergy gate.
2. **Factor 2 — Zero-Preserving Nonnegative Base & 1-Step Proximal `EndpointDiT` (`scfpt/model.py`, `scfpt/ot.py`)**: Anchors transport to the detached Factor-1 mean target via bounded multiplicative scaling ($r_{\max}=2.0$) plus a nonnegative offset, then adds a zero-mean cell-level dispersion residual modulated by a learned gene-wise heterogeneity gate in a single forward pass trained with centered 1-to-1 Sinkhorn optimal transport.
3. **Factor 3 — Training-Free Poisson-Inspired Hurdle Support Calibration (`scfpt/hurdle.py`)**: Restores exact binary zeros at export without retraining by anchoring target detection rates to unperturbed control statistics $(\mu_{0,g}, p_{0,g})$ with $\gamma=1.0$ and deterministic Top-$k_g$ selection. The calibration module is model-agnostic and transfers directly to other continuous predictors (e.g., STATE-SE, STATE-HVG, Linear Ridge, scDFM).
4. **Zero-Shot Unseen-Cell-Line Inference (`scfpt/model.py`, `scripts/predict.py`)**: Without modifying the architecture or adding learnable parameters, unseen cellular contexts ($c^* \notin \mathcal{C}_{\mathrm{src}}$) average Factor-1 mean-shift predictions across all trained source-context embeddings in **output space** while anchoring basal expression and Stage-3 Hurdle calibration to unperturbed target-context controls (`map_controls=true`), and substitute the trained source-embedding centroid $\bar{e}_{\mathrm{src}}$ into `EndpointDiT`'s `adaLN-Zero` modulation.

---

## Repository Structure

```text
scFPT/
├── README.md                  # Project documentation
├── LICENSE                    # MIT License
├── requirements.txt           # Minimal Python dependencies
├── .gitignore                 # Excludes datasets, checkpoints, caches, and secrets
├── configs/
│   ├── replogle.json          # Replogle 4-context few-shot & zero-shot CRISPRi (80 epochs)
│   ├── norman.json            # Norman Holdout & Additive CRISPRa (180 epochs)
│   └── combosciplex.json      # ComboSciPlex two-drug combinations (300 epochs)
├── scfpt/
│   ├── config.py              # Minimal ModelConfig, LossConfig, TrainConfig, HurdleConfig
│   ├── model.py               # scFPT architecture (Factors 1 & 2)
│   ├── ot.py                  # Centered 1-to-1 Sinkhorn OT + variance-preserving proximal targets
│   ├── losses.py              # Gradient-isolated L_total = L_mean + L_flow
│   ├── hurdle.py              # Training-free Stage 3 Poisson-Hurdle calibration (Factor 3)
│   ├── data.py                # Data pack loader and leak-free training reference builders
│   ├── trainer.py             # Fixed-budget epoch trainer with EMA weights
│   └── metrics.py             # Exact full-cell Energy Distance, unbiased MMD², SW1, W1_gene, ZF-MAE
├── scripts/
│   ├── prepare_pack.py        # Convert a preprocessed .h5ad dataset into an scFPT .pt pack
│   ├── train.py               # Train scFPT from a JSON config
│   ├── predict.py             # One-step inference + optional Hurdle export to .h5ad
│   ├── apply_hurdle.py        # Apply standalone Poisson-Hurdle calibration to any baseline .h5ad
│   └── evaluate.py            # Compute mean and single-cell distributional metrics
└── tests/
    └── test_scfpt_smoke.py    # End-to-end synthetic smoke tests (single-gene, double-gene, drug-pair, zero-shot)
```

---

## Installation

Python 3.10+ and PyTorch 2.2+ are recommended.

```bash
git clone https://github.com/zzw66wly/scFPT.git
cd scFPT
pip install -r requirements.txt
```

Verify the installation with the built-in synthetic smoke test (runs on CPU in a few seconds):

```bash
python -m unittest tests/test_scfpt_smoke.py -v
```

---

## Data Preparation

All datasets analyzed in the paper are publicly available from their original publications:

- **Replogle Perturb-seq** (K562, HepG2, Jurkat, RPE1; 2,000 HVGs): Replogle et al., *Cell* (2022).
- **Norman Combinatorial CRISPRa** (K562; 5,029 genes): Norman et al., *Science* (2019).
- **ComboSciPlex Chemical Screen** (A549; 5,000 genes): Srivatsan et al., *Science* (2020).
- **Pretrained Priors**: ESM-2 (`facebook/esm2_t33_650M_UR50D`) protein-sequence embeddings and GenePT literature embeddings.

Each benchmark is stored as a lightweight `.pt` pack dictionary with keys:

| Key | Description |
|---|---|
| `counts` | Nonnegative log-normalized expression matrix `[N_cells, G]` |
| `gene_names` | List of `G` measured gene symbols in the expression panel |
| `gene_vocab` | List of `N_targets` perturbation names (genes or drugs) |
| `contexts` | List of cellular context names (e.g., `["K562", "HepG2", "Jurkat", "RPE1"]`) |
| `modes` | List of perturbation modes (e.g., `["CRISPRi"]` or `["CRISPRa"]`) |
| `groups` | List of condition dicts: `{"split": "train"/"val"/"test", "context": int, "genes": [int, ...], "mode": int, "rows": LongTensor, "controls": LongTensor}` |

Feature banks (`.pt`) store either `{"gene_vocab": [...], "embeddings": FloatTensor[N, D], "available": BoolTensor[N]}` or a `{name: vector}` dictionary. You can convert any preprocessed `.h5ad` file directly into an scFPT `.pt` pack with:

```bash
python scripts/prepare_pack.py \
  --h5ad path/to/dataset.h5ad \
  --output data/replogle/index.pt \
  --cond-col gene \
  --split-col split \
  --context-col cell_line \
  --ctrl-label non-targeting
```

Update the relative paths under `"paths"` in `configs/*.json` to point to your local data directory.

---

## Usage

### 1. Train scFPT

```bash
# Replogle 4-context cross-cell-line CRISPRi
python scripts/train.py --config configs/replogle.json

# Norman combinatorial CRISPRa (Holdout or Additive)
python scripts/train.py --config configs/norman.json

# ComboSciPlex chemical combinations
python scripts/train.py --config configs/combosciplex.json
```

Training computes all references (`train_ctrl_mean`, `train_mean_delta_ref`, SVD basis $U_{128}$, `target_to_panel_idx`, and training-only `single_delta_bank`) exclusively from `split == "train"` groups and saves `final.pt` (containing both raw and EMA weights) to `run_dir`.

### 2. One-Step Inference & Stage 3 Hurdle Export (Few-Shot & Unseen-Cell-Line Zero-Shot)

`scripts/predict.py` automatically supports both **seen** cellular contexts (few-shot) and **unseen** cellular contexts (zero-shot leave-one-cell-line-out). For unseen contexts (`train_ctrl_mean_valid[c*] == False`), it automatically attaches the unperturbed target-context control-pool anchor $\mu_{0,c^*}$, performs parameter-free output-space context ensembling across trained source contexts in Factor 1, substitutes the source-embedding centroid $\bar{e}_{\mathrm{src}}$ into `EndpointDiT`, and anchors Stage 3 Poisson-Hurdle to $(\mu_{0,c^*}, p_{0,c^*})$:

```bash
# Default: one-step transport + training-free Poisson-Hurdle calibration (gamma = 1.0)
python scripts/predict.py \
  --checkpoint runs/replogle/final.pt \
  --split test \
  --output runs/replogle/pred_hurdle.h5ad

# Bare continuous export (without Stage 3 Hurdle calibration)
python scripts/predict.py \
  --checkpoint runs/replogle/final.pt \
  --split test \
  --no-hurdle \
  --output runs/replogle/pred_bare.h5ad
```

### 3. Transfer Standalone Poisson-Hurdle Calibration to Any Baseline

```bash
python scripts/apply_hurdle.py \
  --pred-h5ad path/to/baseline_predictions.h5ad \
  --train-ctrl-h5ad path/to/train_controls.h5ad \
  --output-h5ad path/to/baseline_hurdle.h5ad \
  --cond-col condition \
  --ctrl-label non-targeting \
  --gamma 1.0
```

### 4. Evaluate Mean & Single-Cell Distributional Fidelity

```bash
python scripts/evaluate.py \
  --pred-h5ad runs/replogle/pred_hurdle.h5ad \
  --real-h5ad path/to/ground_truth_test.h5ad \
  --cond-col condition \
  --output-json runs/replogle/eval_summary.json
```

---

## Citation

If you find scFPT useful in your research, please cite:

```bibtex
@article{zhang2026scfpt,
  title   = {scFPT: Factorized Population Transport for Single-Cell Perturbation Prediction},
  author  = {Zhang, Zewen and Zhang, Xiujun},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
