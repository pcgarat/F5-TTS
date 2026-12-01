"""Validación de los ejemplos .toml que consume `f5_tts.infer.infer_cli`."""

from pathlib import Path

import pytest


try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib


F5_TTS_DIR = Path(__file__).resolve().parents[1] / "src" / "f5_tts"
EXAMPLES_DIR = F5_TTS_DIR / "infer" / "examples"
EXAMPLE_TOMLS = sorted(EXAMPLES_DIR.rglob("*.toml"))


def _load(toml_path):
    with open(toml_path, "rb") as f:
        return tomllib.load(f)


def _resolve(relative_path):
    # infer_cli resuelve las rutas que contienen "infer/examples/" contra el paquete
    return F5_TTS_DIR / relative_path


def test_examples_are_present():
    assert EXAMPLE_TOMLS, f"no se encontró ningún .toml en {EXAMPLES_DIR}"


@pytest.mark.parametrize("toml_path", EXAMPLE_TOMLS, ids=lambda path: path.relative_to(EXAMPLES_DIR).as_posix())
def test_example_parses_and_defines_model(toml_path):
    config = _load(toml_path)

    assert config["model"]
    assert config.get("ref_audio")
    # O bien texto, o bien un fichero de texto con lo que generar
    assert config.get("gen_text") or config.get("gen_file")


@pytest.mark.parametrize("toml_path", EXAMPLE_TOMLS, ids=lambda path: path.relative_to(EXAMPLES_DIR).as_posix())
def test_example_reference_audio_exists(toml_path):
    config = _load(toml_path)

    assert _resolve(config["ref_audio"]).is_file(), f"falta el audio de referencia {config['ref_audio']}"

    for voice, voice_config in config.get("voices", {}).items():
        assert _resolve(voice_config["ref_audio"]).is_file(), f"falta el audio de referencia de la voz '{voice}'"


@pytest.mark.parametrize("toml_path", EXAMPLE_TOMLS, ids=lambda path: path.relative_to(EXAMPLES_DIR).as_posix())
def test_example_gen_file_exists(toml_path):
    gen_file = _load(toml_path).get("gen_file")

    if gen_file:
        assert _resolve(gen_file).is_file(), f"falta el fichero de texto {gen_file}"
