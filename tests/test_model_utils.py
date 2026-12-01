"""Tests de las utilidades de `f5_tts.model.utils` y `f5_tts.device_utils`.

Requieren torch (y rjieba/pypinyin para el tokenizer), así que se saltan en
entornos sin las dependencias completas del proyecto.
"""

import pytest


torch = pytest.importorskip("torch", reason="requiere torch instalado")

from f5_tts.device_utils import get_default_device, is_npu_available  # noqa: E402
from f5_tts.model.utils import convert_char_to_pinyin, get_tokenizer, repetition_found  # noqa: E402


VALID_DEVICES = {"cuda", "npu", "xpu", "mps", "cpu"}


def test_get_default_device_returns_known_device():
    assert get_default_device() in VALID_DEVICES


def test_is_npu_available_returns_bool():
    assert isinstance(is_npu_available(), bool)


def test_byte_tokenizer_has_no_vocab_map():
    vocab_char_map, vocab_size = get_tokenizer("unused", tokenizer="byte")

    assert vocab_char_map is None
    assert vocab_size == 256


def test_pinyin_tokenizer_starts_with_space():
    vocab_char_map, vocab_size = get_tokenizer("Emilia_ZH_EN", tokenizer="pinyin")

    assert vocab_char_map[" "] == 0
    assert vocab_size == len(vocab_char_map)


def test_repetition_found_detects_loops():
    assert repetition_found("ab" * 11)
    assert not repetition_found("the quick brown fox jumps over the lazy dog")


def test_convert_char_to_pinyin_keeps_latin_text():
    [converted] = convert_char_to_pinyin(["hello world"])

    assert "".join(converted).replace(" ", "") == "helloworld"
