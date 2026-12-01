"""Comprobaciones del script `eval_infer_batch.sh`.

Se ejecuta con `PYTHON=echo` para validar la expansión de parámetros sin cargar
modelos ni requerir GPU.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "src" / "f5_tts" / "eval" / "eval_infer_batch.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash no disponible")


def _run(*args, **overrides):
    env = {
        **os.environ,
        "PYTHON": "echo",
        "ACCELERATE": "echo",
        **overrides,
    }
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def test_script_is_syntactically_valid():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_defaults_match_documented_behaviour():
    stdout = _run("--infer-only").stdout

    assert "Model: F5TTS_v1_Base" in stdout
    assert "Ckpt steps: 1250000" in stdout
    assert "Seeds: 0 1 2" in stdout
    assert "seedtts_test_zh seedtts_test_en ls_pc_test_clean" in stdout
    assert "GPUs: [0,1,2,3,4,5,6,7]" in stdout


def test_parameters_are_overridable():
    stdout = _run(
        "--infer-only",
        MODEL_NAME="F5TTS_Base",
        SEEDS="7",
        CKPTSTEPS="42",
        TASKS="seedtts_test_en",
        GPUS="[3]",
    ).stdout

    assert "Model: F5TTS_Base" in stdout
    assert "Ckpt steps: 42" in stdout
    assert "Seeds: 7" in stdout
    assert "GPUs: [3]" in stdout
    assert "-s 7 -n F5TTS_Base -t seedtts_test_en -c 42" in stdout
    # Sólo se lanza la tarea pedida
    assert "seedtts_test_zh" not in stdout
    assert "ls_pc_test_clean" not in stdout


def test_infer_only_skips_evaluation():
    stdout = _run("--infer-only", SEEDS="0", TASKS="seedtts_test_en").stdout

    assert "Execute infer tasks only" in stdout
    assert "eval_seedtts_testset.py" not in stdout
    assert "eval_utmos.py" not in stdout


def test_full_pipeline_runs_evaluation():
    stdout = _run(SEEDS="0", TASKS="seedtts_test_en", GPUS="[0]").stdout

    assert "Execute full pipeline" in stdout
    assert "eval_seedtts_testset.py -e wer -l en" in stdout
    assert "eval_seedtts_testset.py -e sim -l en" in stdout
    assert "eval_utmos.py" in stdout


def test_offline_mode_forwards_local_flag():
    stdout = _run("--infer-only", OFFLINE_MODE="true", SEEDS="0", TASKS="seedtts_test_en").stdout

    assert "--local" in stdout


def test_unknown_task_is_skipped():
    completed = _run(SEEDS="0", TASKS="not_a_task", GPUS="[0]")

    assert "Unknown task: not_a_task, skipping eval" in completed.stdout


def test_unknown_argument_fails():
    completed = subprocess.run(
        ["bash", str(SCRIPT), "--nope"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHON": "echo", "ACCELERATE": "echo"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "Unknown parameter: --nope" in completed.stdout
