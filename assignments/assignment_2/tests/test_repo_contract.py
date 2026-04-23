from __future__ import annotations

import json
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


class RepoContractTests(unittest.TestCase):
    def test_train_and_evaluate_scripts_have_no_remaining_todos(self) -> None:
        todo_marker = "TODO" + "(student)"
        for relative_path in ("scripts/train.py", "scripts/evaluate.py"):
            source = (ROOT / relative_path).read_text(encoding="utf-8")
            self.assertNotIn(todo_marker, source, relative_path)
            self.assertNotIn("raise NotImplementedError", source, relative_path)

    def test_required_model_configs_exist_and_match_assignment_shape(self) -> None:
        for relative_path in ("configs/models/xs.json", "configs/models/s.json", "configs/models/m.json"):
            config = json.loads((ROOT / relative_path).read_text(encoding="utf-8"))
            self.assertEqual(config["model_type"], "llama")
            self.assertEqual(config["max_position_embeddings"], 512)
            self.assertTrue(config["tie_word_embeddings"])

    def test_experiment_configs_for_pilot_and_scaleup_exist(self) -> None:
        expected_configs = (
            "configs/experiments/pilot_s.yaml",
            "configs/experiments/pilot_s_lr3e4.yaml",
            "configs/experiments/pilot_s_lr8e4.yaml",
            "configs/experiments/pilot_xs.yaml",
            "configs/experiments/pilot_m.yaml",
            "configs/experiments/scaleup_m.yaml",
        )
        for relative_path in expected_configs:
            self.assertTrue((ROOT / relative_path).is_file(), relative_path)

    def test_bonus_backend_configs_match_two_gpu_scaleup_shape(self) -> None:
        ddp = yaml.safe_load(
            (ROOT / "accelerate_configs/two_gpu_ddp.yaml").read_text(encoding="utf-8")
        )
        fsdp = yaml.safe_load(
            (ROOT / "accelerate_configs/two_gpu_fsdp.yaml").read_text(encoding="utf-8")
        )
        deepspeed = yaml.safe_load(
            (ROOT / "accelerate_configs/two_gpu_deepspeed.yaml").read_text(encoding="utf-8")
        )

        for backend_config in (fsdp, deepspeed):
            self.assertEqual(backend_config["num_processes"], ddp["num_processes"])
            self.assertEqual(backend_config["num_machines"], ddp["num_machines"])
            self.assertEqual(backend_config["mixed_precision"], ddp["mixed_precision"])
            self.assertEqual(backend_config["rdzv_backend"], ddp["rdzv_backend"])

        self.assertEqual(fsdp["distributed_type"], "FSDP")
        self.assertEqual(deepspeed["distributed_type"], "DEEPSPEED")
        self.assertEqual(deepspeed["deepspeed_config"]["gradient_accumulation_steps"], 4)

    def test_bonus_launcher_reuses_final_scaleup_experiment_configs(self) -> None:
        script = (ROOT / "scripts/run_bonus_backends.sh").read_text(encoding="utf-8")
        self.assertIn('EXPERIMENT_CONFIG="configs/experiments/final_s.yaml"', script)
        self.assertIn('EXPERIMENT_CONFIG="configs/experiments/final_m.yaml"', script)
        self.assertIn("--output-dir-override", script)
        self.assertIn("accelerate_configs/two_gpu_ddp.yaml", script)
        self.assertIn("accelerate_configs/two_gpu_fsdp.yaml", script)
        self.assertIn("accelerate_configs/two_gpu_deepspeed.yaml", script)
        self.assertTrue((ROOT / "scripts/summarize_bonus_backends.py").is_file())


if __name__ == "__main__":
    unittest.main()
