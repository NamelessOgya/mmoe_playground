from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataset_generation import generate_dataset, get_preset_config, save_dataset
from experiments.compare import collect_runs
from experiments.train import train_one_run
from models import MODEL_REGISTRY, build_model


class TestModelsAndTrainingPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_all_models_forward_backward_2task_and_4task(self) -> None:
        bsz = 32
        for num_tasks in (2, 4):
            u = torch.randint(0, 100, (bsz,), device=self.device)
            i = torch.randint(0, 80, (bsz,), device=self.device)
            t = torch.randint(0, 8, (bsz,), device=self.device)
            y = torch.randint(0, 2, (bsz, num_tasks), device=self.device).float()

            for name in MODEL_REGISTRY:
                model = build_model(
                    name,
                    num_users=100,
                    num_items=80,
                    num_topics=8,
                    num_tasks=num_tasks,
                    embed_dim=16,
                    tower_dim=16,
                    hidden_dim=32,
                    num_experts=4,
                    num_spec_experts=2,
                    num_shared_experts=2,
                ).to(self.device)
                model.train()
                out = model(u, i, t)
                self.assertEqual(out.logits.shape, (bsz, num_tasks), msg=f"{name} T={num_tasks}")
                self.assertFalse(torch.isnan(out.logits).any(), msg=f"{name} NaN logits")

                loss = torch.nn.functional.binary_cross_entropy_with_logits(out.logits, y)
                if out.aux_loss is not None:
                    loss = loss + out.aux_loss
                loss.backward()

                if name != "shared_bottom":
                    self.assertIn("main", out.gate_weights, msg=f"{name} missing main gate")
                    gw = out.gate_weights["main"].detach()
                    self.assertEqual(gw.shape[0], bsz)
                    self.assertEqual(gw.shape[1], num_tasks)
                    self.assertTrue((gw >= -1e-6).all(), msg=f"{name} negative gate weight")
                    row_sums = gw.sum(dim=-1)
                    torch.testing.assert_close(
                        row_sums, torch.ones_like(row_sums), atol=1e-4, rtol=1e-4
                    )

    def test_stem_stop_gradient_isolates_other_task_embeddings(self) -> None:
        model = build_model(
            "stem",
            num_users=50,
            num_items=50,
            num_topics=4,
            num_tasks=2,
            embed_dim=16,
            tower_dim=16,
            hidden_dim=32,
        ).to(self.device)
        u = torch.randint(0, 50, (16,), device=self.device)
        i = torch.randint(0, 50, (16,), device=self.device)
        t = torch.randint(0, 4, (16,), device=self.device)

        out = model(u, i, t)
        # Backprop ONLY from task 1 logit
        loss_task1 = out.logits[:, 1].sum()
        loss_task1.backward()

        # Task 0 specific user/item embeddings must receive ZERO gradient (Stop-Gradient)
        for emb in (model.user_spec_embs[0], model.item_spec_embs[0]):
            g = emb.weight.grad
            self.assertTrue(g is None or float(g.abs().max()) == 0.0)
        # Task 1 specific and shared embeddings must receive non-zero gradient
        self.assertIsNotNone(model.user_spec_embs[1].weight.grad)
        self.assertGreater(float(model.user_spec_embs[1].weight.grad.abs().max()), 0.0)
        self.assertIsNotNone(model.user_shared_emb.weight.grad)
        self.assertGreater(float(model.user_shared_emb.weight.grad.abs().max()), 0.0)

    def test_home_hierarchy_mask_blocks_cross_group_experts(self) -> None:
        model = build_model(
            "home",
            num_users=50,
            num_items=50,
            num_topics=4,
            num_tasks=4,
            embed_dim=16,
            tower_dim=16,
            hidden_dim=32,
            num_spec_experts=2,
            num_shared_experts=2,
        ).to(self.device)
        model.eval()
        u = torch.randint(0, 50, (16,), device=self.device)
        i = torch.randint(0, 50, (16,), device=self.device)
        t = torch.randint(0, 4, (16,), device=self.device)
        out = model(u, i, t)
        gw = out.gate_weights["main"].detach().cpu()  # (B, 4, 10)
        # Tasks 0,1 are group 0 (experts 0..3 + shared 8..9); experts 4..7 must be ~0
        self.assertLess(float(gw[:, 0:2, 4:8].abs().max()), 1e-6)
        # Tasks 2,3 are group 1 (experts 4..7 + shared 8..9); experts 0..3 must be ~0
        self.assertLess(float(gw[:, 2:4, 0:4].abs().max()), 1e-6)

    def test_train_one_run_and_compare_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cfg = get_preset_config(
                "corr_neg", num_users=200, num_items=100, num_samples=4000, seed=42
            )
            ds_dir = save_dataset(generate_dataset(cfg), tmp_path / "data" / cfg.name)
            runs_root = tmp_path / "runs"

            run_dir = train_one_run(
                model_name="mmoe",
                dataset_dir=ds_dir,
                output_root=runs_root,
                epochs=2,
                batch_size=256,
                embed_dim=16,
                tower_dim=16,
                hidden_dim=32,
                num_experts=4,
                seed=42,
            )

            for fname in (
                "config.json",
                "checkpoint_best.pt",
                "history.json",
                "test_metrics.json",
                "gate_weights_history.npz",
                "gate_evolution.png",
            ):
                self.assertTrue((run_dir / fname).exists(), msg=f"Missing {fname}")

            with (run_dir / "history.json").open("r", encoding="utf-8") as f:
                hist = json.load(f)
            # Epoch 0 + 2 trained epochs = 3 entries
            self.assertEqual(len(hist), 3)
            self.assertIn("mean_gate_weights", hist[0]["gate"])

            with np.load(run_dir / "gate_weights_history.npz") as npz:
                self.assertEqual(npz["epochs_gate_weights"].shape, (3, 2, 4))
                self.assertEqual(npz["test_topic_gate_weights"].shape, (8, 2, 4))

            df = collect_runs(runs_root)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.loc[0, "model"], "mmoe")

    def test_early_stopping_and_lr_scheduler(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cfg = get_preset_config(
                "corr_neg", num_users=150, num_items=80, num_samples=2000, seed=7
            )
            ds_dir = save_dataset(generate_dataset(cfg), tmp_path / "data" / cfg.name)
            run_dir = train_one_run(
                model_name="mmoe",
                dataset_dir=ds_dir,
                output_root=tmp_path / "runs",
                epochs=10,
                batch_size=256,
                lr=1e-3,
                patience=2,
                min_delta=0.99,  # Impossible improvement -> must trigger early stop
                scheduler="plateau",
                lr_patience=1,
                embed_dim=16,
                tower_dim=16,
                hidden_dim=32,
                num_experts=4,
                seed=7,
                save_plot=False,
            )
            with (run_dir / "test_metrics.json").open("r", encoding="utf-8") as f:
                res = json.load(f)
            self.assertTrue(res["early_stopped"])
            self.assertLess(res["stopped_epoch"], 10)
            with (run_dir / "history.json").open("r", encoding="utf-8") as f:
                hist = json.load(f)
            self.assertIn("lr", hist[-1])


if __name__ == "__main__":
    unittest.main()
