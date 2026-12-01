"""Validación de los ficheros de configuración de entrenamiento (Hydra)."""

import warnings
from pathlib import Path

import pytest


OmegaConf = pytest.importorskip("omegaconf", reason="omegaconf se instala con hydra-core").OmegaConf

F5_TTS_DIR = Path(__file__).resolve().parents[1] / "src" / "f5_tts"
CONFIG_DIR = F5_TTS_DIR / "configs"
CONFIG_FILES = sorted(CONFIG_DIR.glob("*.yaml"))

REQUIRED_SECTIONS = ("hydra", "datasets", "optim", "model", "ckpts")


@pytest.fixture(scope="module", autouse=True)
def hydra_resolvers():
    # Hydra registra el resolver `now`; se simula para resolver los configs sin hydra instalado
    register = getattr(OmegaConf, "register_resolver", None) or OmegaConf.register_new_resolver
    with warnings.catch_warnings():
        # omegaconf marca el registro de resolvers como deprecado: no es ruido relevante aquí
        warnings.simplefilter("ignore", UserWarning)
        try:
            register("now", lambda pattern: "1970-01-01_00-00-00")
        except (AssertionError, ValueError):  # ya registrado en esta sesión
            pass


def test_configs_are_present():
    assert CONFIG_FILES, f"no se encontró ningún .yaml en {CONFIG_DIR}"


@pytest.mark.parametrize("config_path", CONFIG_FILES, ids=lambda path: path.stem)
def test_config_has_required_sections(config_path):
    config = OmegaConf.load(config_path)

    for section in REQUIRED_SECTIONS:
        assert section in config, f"{config_path.name} no define la sección '{section}'"


@pytest.mark.parametrize("config_path", CONFIG_FILES, ids=lambda path: path.stem)
def test_config_resolves_interpolations(config_path):
    # resolve=True falla si una interpolación apunta a una clave inexistente
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)

    assert config["model"]["name"]
    assert config["model"]["backbone"] in ("DiT", "UNetT", "MMDiT")
    assert config["model"]["arch"]["dim"] > 0
    assert config["model"]["mel_spec"]["mel_spec_type"] in ("vocos", "bigvgan")
    assert config["datasets"]["batch_size_per_gpu"] > 0
    assert config["datasets"]["batch_size_type"] in ("frame", "sample")
    assert config["optim"]["learning_rate"] > 0
    assert config["ckpts"]["save_per_updates"] > 0
    assert config["ckpts"]["save_dir"]
