"""End-to-end synthetic smoke tests for finalized scFPT (single-gene, double-gene, drug-pair, Hurdle)."""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys
import unittest

import anndata as ad
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scfpt.config import LossConfig, ModelConfig, TrainConfig, scFPTConfig
from scfpt.hurdle import fit_ctrl_hurdle_params, hurdle_support_project
from scfpt.losses import scfpt_loss
from scfpt.metrics import evaluate_condition_pair
from scfpt.model import TransportConditions, scFPT
from scfpt.trainer import train_scfpt
from scripts.predict import predict_split


def _make_synthetic_pack(
    tmpdir: Path,
    *,
    n_genes: int = 32,
    n_targets: int = 10,
    include_combos: bool = True,
    with_aux: bool = True,
    drug_mode: bool = False,
) -> scFPTConfig:
    rng = np.random.default_rng(7)
    n_ctrl = 40
    # Zero-inflated nonnegative log-expression controls
    ctrl = np.maximum(rng.normal(0.4, 0.8, size=(n_ctrl, n_genes)), 0.0).astype(np.float32)

    all_rows = [ctrl]
    groups = []
    cursor = n_ctrl
    ctrl_idx = torch.arange(n_ctrl, dtype=torch.long)

    # Single-perturbation training groups
    for tid in range(6):
        shift = rng.normal(0.0, 0.25, size=(1, n_genes)).astype(np.float32)
        if not drug_mode:
            shift[0, tid] = -0.3
        treated = np.maximum(ctrl[:16] + shift, 0.0).astype(np.float32)
        all_rows.append(treated)
        rows = torch.arange(cursor, cursor + len(treated), dtype=torch.long)
        cursor += len(treated)
        groups.append({"split": "train", "context": 0, "genes": [tid], "mode": 0, "rows": rows, "controls": ctrl_idx})

    # Optional combinatorial training & test groups
    if include_combos:
        for pair, split in [([0, 1], "train"), ([2, 3], "train"), ([4, 5], "test")]:
            shift = rng.normal(0.0, 0.3, size=(1, n_genes)).astype(np.float32)
            treated = np.maximum(ctrl[:16] + shift, 0.0).astype(np.float32)
            all_rows.append(treated)
            rows = torch.arange(cursor, cursor + len(treated), dtype=torch.long)
            cursor += len(treated)
            groups.append({"split": split, "context": 0, "genes": pair, "mode": 0, "rows": rows, "controls": ctrl_idx})
    else:
        treated = np.maximum(ctrl[:16] + 0.1, 0.0).astype(np.float32)
        all_rows.append(treated)
        rows = torch.arange(cursor, cursor + len(treated), dtype=torch.long)
        groups.append({"split": "test", "context": 0, "genes": [6], "mode": 0, "rows": rows, "controls": ctrl_idx})

    counts = torch.from_numpy(np.concatenate(all_rows, axis=0))
    gene_names = [f"GENE_{i}" for i in range(n_genes)]
    gene_vocab = [f"DRUG_{i}" if drug_mode else f"GENE_{i}" for i in range(n_targets)]

    data_path = tmpdir / "pack.pt"
    torch.save(
        {
            "counts": counts,
            "gene_names": gene_names,
            "gene_vocab": gene_vocab,
            "contexts": ["CTX0"],
            "modes": ["PERT"],
            "groups": groups,
        },
        data_path,
    )

    feat_dim = 24
    feat_path = tmpdir / "features.pt"
    torch.save(
        {
            "gene_vocab": gene_vocab,
            "embeddings": torch.randn(n_targets, feat_dim),
            "available": torch.ones(n_targets, dtype=torch.bool),
        },
        feat_path,
    )

    aux_path = ""
    if with_aux:
        aux_dim = 16
        aux_p = tmpdir / "aux_features.pt"
        torch.save(
            {
                "gene_vocab": gene_vocab,
                "embeddings": torch.randn(n_targets, aux_dim),
                "available": torch.ones(n_targets, dtype=torch.bool),
            },
            aux_p,
        )
        aux_path = str(aux_p)

    return scFPTConfig(
        data_path=str(data_path),
        features_path=str(feat_path),
        aux_features_path=aux_path,
        run_dir=str(tmpdir / "run"),
        model=ModelConfig(
            n_genes=n_genes,
            n_targets=n_targets,
            n_contexts=1,
            n_modes=1,
            width=32,
            depth=2,
            heads=4,
            population_depth=1,
            slots=8,
            feature_dim=feat_dim,
            aux_feature_dim=16 if with_aux else 0,
            mean_hidden_dim=64,
            mean_num_queries=4,
            mean_basis_dim=8,
            mean_basis_orth_scale=0.0,
            cis_head=True,
            additive_combo=include_combos,
            synergy_gate=include_combos,
        ),
        loss=LossConfig(
            single_anchor_weight=1.0 if include_combos else 0.0,
            synergy_gate_sparsity_weight=0.02 if include_combos else 0.0,
            proximal_residual_weight=0.1 if include_combos else 0.0,
            mmd_genes=16,
            ot_iterations=10,
            ot_subspace_genes=16,
            ot_proximal_top_k=16,
        ),
        train=TrainConfig(
            epochs=2,
            batch_size=4,
            set_size=16,
            lr=1e-3,
            device="cpu",
            precision="fp32",
            log_every=0,
            save_every=2,
        ),
    )


class TestScFPTSmoke(unittest.TestCase):
    def test_single_gene_training_and_hurdle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_synthetic_pack(Path(td), include_combos=False, with_aux=True, drug_mode=False)
            ckpt_path = train_scfpt(cfg)
            self.assertTrue(ckpt_path.exists())

    def test_double_gene_permutation_invariance_and_training(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_synthetic_pack(Path(td), include_combos=True, with_aux=True, drug_mode=False)
            ckpt_path = train_scfpt(cfg)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

            features = torch.randn(cfg.model.n_targets, cfg.model.feature_dim)
            avail = torch.ones(cfg.model.n_targets, dtype=torch.bool)
            aux = torch.randn(cfg.model.n_targets, cfg.model.aux_feature_dim)
            model = scFPT(cfg.model, features, avail, aux, avail)
            model.load_state_dict(ckpt["ema_state"], strict=True)
            model.eval()

            z0 = torch.relu(torch.randn(1, 16, cfg.model.n_genes))
            cond_ab = TransportConditions(z0, torch.tensor([[4, 5]]), torch.tensor([[0, 0]]), torch.tensor([0]))
            cond_ba = TransportConditions(z0, torch.tensor([[5, 4]]), torch.tensor([[0, 0]]), torch.tensor([0]))
            out_ab = model.sample_bare(cond_ab)
            out_ba = model.sample_bare(cond_ba)
            self.assertTrue(torch.allclose(out_ab, out_ba, atol=1e-5))

    def test_drug_combo_training_and_zero_cis(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_synthetic_pack(Path(td), include_combos=True, with_aux=False, drug_mode=True)
            ckpt_path = train_scfpt(cfg)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            # Drug targets have no panel column -> all target_to_panel_idx == -1
            self.assertTrue((ckpt["model_state"]["mean_response.target_to_panel_idx"] == -1).all())

    def test_hurdle_mean_conservation_and_metrics(self) -> None:
        rng = np.random.default_rng(0)
        ctrl = np.maximum(rng.normal(0.3, 0.7, size=(64, 32)), 0.0)
        bare = rng.normal(0.4, 0.5, size=(64, 32))
        mu0, p0 = fit_ctrl_hurdle_params(ctrl)
        cal = hurdle_support_project(bare, mu0, p0, gamma=1.0)
        self.assertGreaterEqual(float(cal.min()), 0.0)
        target_mean = np.clip(bare.mean(axis=0), 0.0, None)
        np.testing.assert_allclose(cal.mean(axis=0), target_mean, atol=1e-5)

        m = evaluate_condition_pair(cal, ctrl, ctrl_mean=mu0)
        self.assertIn("energy_u", m)
        self.assertIn("mmd2_unbiased", m)
        self.assertIn("zero_frac_mae", m)

    def test_unseen_context_zeroshot_inference_and_predict(self) -> None:
        """Verify Eq. (10) output-space source-context ensembling & dynamic control anchoring on an unseen cell line."""
        with tempfile.TemporaryDirectory() as td:
            tmpdir = Path(td)
            rng = np.random.default_rng(11)
            n_genes, n_targets, n_contexts = 32, 8, 4
            all_rows, groups = [], []
            cursor = 0
            ctrl_pools = {}
            for ctx in range(n_contexts):
                ctrl = np.maximum(rng.normal(0.3 + 0.08 * ctx, 0.7, size=(32, n_genes)), 0.0).astype(np.float32)
                all_rows.append(ctrl)
                ctrl_pools[ctx] = torch.arange(cursor, cursor + len(ctrl), dtype=torch.long)
                cursor += len(ctrl)

            # Train strictly on contexts 0, 1, 2; hold out context 3 completely (zero-shot unseen cell line)
            for ctx in range(3):
                for tid in range(4):
                    base_c = all_rows[ctx][:16]
                    shift = rng.normal(0.0, 0.2, size=(1, n_genes)).astype(np.float32)
                    treated = np.maximum(base_c + shift, 0.0).astype(np.float32)
                    all_rows.append(treated)
                    rows = torch.arange(cursor, cursor + len(treated), dtype=torch.long)
                    cursor += len(treated)
                    groups.append({"split": "train", "context": ctx, "genes": [tid], "mode": 0, "rows": rows, "controls": ctrl_pools[ctx]})

            for tid in (0, 5):
                treated = np.maximum(all_rows[3][:16] + 0.15, 0.0).astype(np.float32)
                all_rows.append(treated)
                rows = torch.arange(cursor, cursor + len(treated), dtype=torch.long)
                cursor += len(treated)
                groups.append({"split": "test", "context": 3, "genes": [tid], "mode": 0, "rows": rows, "controls": ctrl_pools[3]})

            gene_names = [f"GENE_{i}" for i in range(n_genes)]
            gene_vocab = [f"GENE_{i}" for i in range(n_targets)]
            data_path = tmpdir / "zs_pack.pt"
            torch.save(
                {
                    "counts": torch.from_numpy(np.concatenate(all_rows, axis=0)),
                    "gene_names": gene_names,
                    "gene_vocab": gene_vocab,
                    "contexts": ["K562", "HepG2", "Jurkat", "RPE1"],
                    "modes": ["CRISPRi"],
                    "groups": groups,
                },
                data_path,
            )
            feat_path = tmpdir / "feat.pt"
            torch.save(
                {"gene_vocab": gene_vocab, "embeddings": torch.randn(n_targets, 24), "available": torch.ones(n_targets, dtype=torch.bool)},
                feat_path,
            )
            cfg = scFPTConfig(
                data_path=str(data_path),
                features_path=str(feat_path),
                aux_features_path="",
                run_dir=str(tmpdir / "zs_run"),
                model=ModelConfig(
                    n_genes=n_genes, n_targets=n_targets, n_contexts=n_contexts, n_modes=1,
                    width=32, depth=2, heads=4, population_depth=1, slots=8, feature_dim=24,
                    aux_feature_dim=0, mean_hidden_dim=64, mean_num_queries=4, mean_basis_dim=8,
                    mean_basis_orth_scale=0.0, cis_head=True, additive_combo=False, synergy_gate=False,
                    eval_ctrl_pool_anchor=True,
                ),
                loss=LossConfig(mmd_genes=16, ot_iterations=10, ot_subspace_genes=16, ot_proximal_top_k=16),
                train=TrainConfig(epochs=2, batch_size=4, set_size=16, lr=1e-3, device="cpu", precision="fp32", log_every=0, save_every=2),
            )
            ckpt_path = train_scfpt(cfg)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["ema_state"]["train_ctrl_mean_valid"].tolist(), [True, True, True, False])

            # Confirm zero-shot output is strictly invariant to untrained context_embedding[3]
            feat_bank = torch.load(feat_path, map_location="cpu", weights_only=False)
            model = scFPT(cfg.model, feat_bank["embeddings"], feat_bank["available"])
            model.load_state_dict(ckpt["ema_state"], strict=True)
            model.eval()
            model.set_eval_dynamic_ctrl_mean(3, all_rows[3].mean(axis=0))

            z0 = torch.from_numpy(all_rows[3][:16]).unsqueeze(0)
            cond = TransportConditions(z0, torch.tensor([[5]]), torch.tensor([[0]]), torch.tensor([3]))
            out_a = model.sample_bare(cond)
            with torch.no_grad():
                model.context_embedding.weight[3].fill_(999.0)
            out_b = model.sample_bare(cond)
            self.assertTrue(torch.equal(out_a, out_b))

            # Verify end-to-end predict_split with Stage 3 Hurdle on unseen context 3
            out_h5ad = tmpdir / "zs_pred.h5ad"
            predict_split(ckpt_path, split="test", output_path=out_h5ad, apply_hurdle=True, device_str="cpu")
            pred_ad = ad.read_h5ad(out_h5ad)
            self.assertEqual(pred_ad.shape, (32, n_genes))
            self.assertGreaterEqual(float(pred_ad.X.min()), 0.0)


if __name__ == "__main__":
    unittest.main()
