from pathlib import Path


def test_hpc_scripts_pass_detected_num_gpus_to_deepspeed() -> None:
    for script in (Path("scripts/run_hpc.sh"), Path("scripts/run_hpc_speedup.sh")):
        text = script.read_text(encoding="utf-8")

        assert "detect_cuda_device_count" in text
        assert "--num_gpus" in text
        assert "DEEPSPEED_NUM_GPUS" in text


def test_hpc_scripts_launch_deepspeed_with_selected_python() -> None:
    for script in (Path("scripts/run_hpc.sh"), Path("scripts/run_hpc_speedup.sh")):
        text = script.read_text(encoding="utf-8")

        assert '"${PYTHON_BIN}" -m deepspeed.launcher.runner "${DEEPSPEED_LAUNCH_ARGS[@]}"' in text
        assert 'DEEPSPEED_BIN="${DEEPSPEED_BIN:-${PWD}/.venv/bin/deepspeed}"' not in text
        assert '"${DEEPSPEED_BIN}" --num_gpus' not in text


def test_hpc_scripts_preserve_slurm_cuda_visible_devices() -> None:
    for script in (Path("scripts/run_hpc.sh"), Path("scripts/run_hpc_speedup.sh")):
        text = script.read_text(encoding="utf-8")

        assert "DEEPSPEED_LAUNCH_ARGS=()" in text
        assert "make_deepspeed_slot_list" in text
        assert 'DEEPSPEED_LAUNCH_ARGS+=(--include "localhost:${DEEPSPEED_VISIBLE_SLOTS}")' in text
        assert 'DEEPSPEED_LAUNCH_ARGS+=(--include "localhost:${CUDA_VISIBLE_DEVICES}")' not in text
        assert "Detected CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" in text
        assert "DeepSpeed sees ${DEEPSPEED_NUM_GPUS} slot(s)" in text


def test_hpc_scripts_verify_checkpoint_before_evaluate() -> None:
    for script in (Path("scripts/run_hpc.sh"), Path("scripts/run_hpc_speedup.sh")):
        text = script.read_text(encoding="utf-8")

        assert 'refresh_config_outputs "${CONFIG_PATH}"' in text
        assert 'if [[ ! -f "${CHECKPOINT_DIR}/adapter.pt" ]]; then' in text
        assert 'Expected checkpoint adapter was not found' in text


def test_hpc_scripts_can_skip_training_for_eval_only() -> None:
    for script in (Path("scripts/run_hpc.sh"), Path("scripts/run_hpc_speedup.sh")):
        text = script.read_text(encoding="utf-8")

        assert 'USER_RUN_TRAIN="${RUN_TRAIN:-}"' in text
        assert 'print(1 if cfg.get("run", {}).get("train", True) else 0)' in text
        assert 'if [[ "${RUN_TRAIN}" == "1" ||' in text
        assert "Skipping training because RUN_TRAIN=${RUN_TRAIN}" in text


def test_speedup_hpc_script_requests_four_a40_gpus() -> None:
    text = Path("scripts/run_hpc_speedup.sh").read_text(encoding="utf-8")

    assert "#SBATCH -p hexm" in text
    assert "#SBATCH -A hexm" in text
    assert "#SBATCH --gres=gpu:NVIDIAA40:4" in text
