# =============================================================================
#  F5-TTS · Makefile
#  Atajos para entorno, calidad de código, inferencia, entrenamiento, evaluación
#  y Docker. Ejecuta `make help` para ver todos los objetivos disponibles.
#
#  Ejemplos:
#    make setup
#    make infer-gradio PORT=7860
#    make infer-custom REF_AUDIO=mi_voz.wav REF_TEXT="hola" GEN_TEXT="adiós"
#    make train CONFIG=F5TTS_v1_Base.yaml
# =============================================================================

SHELL := /bin/bash
.DEFAULT_GOAL := help

# Carga opcional de .env (si no existe se usan los valores por defecto).
# Precedencia: línea de comandos > .env > valores por defecto de este Makefile.
-include .env

# Modelo por defecto de la interfaz web, configurable desde .env (ver .env.example).
# Sin .env ni variables se usa el checkpoint oficial F5-TTS v1.
export F5TTS_MODEL_NAME F5TTS_CKPT F5TTS_VOCAB F5TTS_MODEL_CFG

# Fichero de entorno para los contenedores, si existe.
ENV_FILE := $(if $(wildcard .env),--env-file .env,)

# ------------------------------------------------------------------ entorno --
# Si existe .venv se usa automáticamente; si no, el intérprete del sistema.
VENV ?= .venv

ifeq ($(wildcard $(VENV)/bin/python),)
PYTHON ?= python3
else
PYTHON ?= $(VENV)/bin/python
endif

PIP := $(PYTHON) -m pip

ifeq ($(wildcard $(VENV)/bin/accelerate),)
ACCELERATE ?= accelerate
else
ACCELERATE ?= $(VENV)/bin/accelerate
endif

INFER_CLI       := $(PYTHON) -m f5_tts.infer.infer_cli
INFER_GRADIO    := $(PYTHON) -m f5_tts.infer.infer_gradio
FINETUNE_GRADIO := $(PYTHON) -m f5_tts.train.finetune_gradio

# ------------------------------------------------------------------ ajustes --
TORCH_VERSION ?= 2.8.0
TORCH_VARIANT ?= cu128

MODEL   ?= F5TTS_v1_Base
CKPT    ?= $(F5TTS_CKPT)
VOCAB   ?= $(F5TTS_VOCAB)
MODEL_CFG ?=
CONFIG  ?= F5TTS_v1_Base.yaml
ARGS    ?=
TOML    ?=

PORT    ?= 7860
# El finetuning toma el puerto siguiente al de inferencia salvo que se fije
# PORT_FT en el entorno (o en .env), de modo que nunca choquen por defecto.
PORT_FT ?= $(shell expr $(PORT) + 1)
HOST    ?= 127.0.0.1
SHARE   ?=

SRV_HOST ?= 0.0.0.0
SRV_PORT ?= 9998

EXP_NAME  ?= F5TTS_v1_Base
DATASET   ?= Emilia_ZH_EN
PRETRAIN  ?=
TOKENIZER ?= pinyin
EPOCHS    ?= 100

RUFF_PATHS ?= src/f5_tts tests
TEST_ARGS  ?=

EVAL_LANG   ?= en
GPUS        ?= 0
GEN_WAV_DIR ?= results/$(MODEL)_1250000/seedtts_test_$(EVAL_LANG)/seed0_euler_nfe32_vocos_ss-1_cfg2.0_speed1.0

# Parámetros de src/f5_tts/eval/eval_infer_batch.sh
MODEL_NAME         ?= $(MODEL)
SEEDS              ?= 0 1 2
CKPTSTEPS          ?= 1250000
TASKS              ?= seedtts_test_zh seedtts_test_en ls_pc_test_clean
LS_TEST_CLEAN_PATH ?= data/LibriSpeech/test-clean
OFFLINE            ?= 0

CSV ?=
OUT ?=

# Descarga de checkpoints desde HuggingFace
REPO  ?= SWivid/F5-TTS
FILES ?= F5TTS_v1_Base/model_1250000.safetensors F5TTS_v1_Base/vocab.txt
DEST  ?= ckpts

# El CLI `hf` vive junto al intérprete del venv; si no existe, se confía en el PATH
HF_CLI := $(if $(wildcard $(dir $(PYTHON))hf),$(dir $(PYTHON))hf,hf)

IMAGE        ?= f5tts:v1
HOST_PORT    ?= $(PORT)
HF_CACHE_VOL ?= f5-tts

CKPT_ARG      := $(if $(CKPT),--ckpt_file $(CKPT),)
VOCAB_ARG     := $(if $(VOCAB),--vocab_file $(VOCAB),)
MODEL_CFG_ARG := $(if $(MODEL_CFG),--model_cfg $(MODEL_CFG),)
SHARE_ARG     := $(if $(filter 1 y yes true,$(SHARE)),--share,)

EVAL_ENV := PYTHON="$(PYTHON)" ACCELERATE="$(ACCELERATE)" \
	MODEL_NAME="$(MODEL_NAME)" SEEDS="$(SEEDS)" CKPTSTEPS="$(CKPTSTEPS)" \
	TASKS="$(TASKS)" LS_TEST_CLEAN_PATH="$(LS_TEST_CLEAN_PATH)" GPUS="$(GPUS)" \
	OFFLINE_MODE=$(if $(filter 1 y yes true,$(OFFLINE)),true,false)

.PHONY: help venv install install-eval install-dev torch submodule setup info \
        download-model hf-list \
        lint format check test test-cov \
        infer-gradio infer-cli infer-multi infer-custom serve \
        train finetune finetune-gradio accelerate-config \
        prepare-csv prepare-ljspeech prepare-libritts prepare-emilia prepare-wenetspeech \
        eval-infer eval-all eval-wer eval-sim eval-utmos \
        docker-build docker-run docker-gradio \
        clean distclean

# =============================================================================
##@ Entorno
# =============================================================================

help: ## Muestra esta ayuda
	@awk 'BEGIN {FS = ":.*## ?"; printf "\nUso: make \033[36m<objetivo>\033[0m [VARIABLE=valor]\n"} \
		/^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } \
		/^[a-zA-Z0-9_.-]+:.*?## / { printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@echo

venv: ## Crea .venv (idempotente) y actualiza pip
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/python -m pip install --upgrade pip setuptools wheel
	@echo "Entorno listo. Actívalo con: source $(VENV)/bin/activate"

install: ## Instala el paquete en modo editable
	$(PIP) install -e .

install-eval: ## Instala el paquete con las dependencias de evaluación (WER/SIM/UTMOS)
	$(PIP) install -e ".[eval]"

install-dev: ## Instala el paquete con dependencias de desarrollo (pytest, pre-commit, ruff) y registra los hooks
	$(PIP) install -e ".[dev]"
	$(PYTHON) -m pre_commit install

torch: ## Instala PyTorch a medida (TORCH_VERSION, TORCH_VARIANT=cu128|cpu|rocm7.2)
	$(PIP) install "torch==$(TORCH_VERSION)+$(TORCH_VARIANT)" \
		"torchaudio==$(TORCH_VERSION)+$(TORCH_VARIANT)" \
		--extra-index-url https://download.pytorch.org/whl/$(TORCH_VARIANT)
	@echo "En macOS/CPU sin sufijo usa directamente: $(PIP) install torch torchaudio"

submodule: ## Inicializa los submódulos (BigVGAN como vocoder opcional)
	git submodule update --init --recursive

setup: ## Puesta a punto completa: .venv + deps de desarrollo + submódulos
	@$(MAKE) --no-print-directory venv
	@$(MAKE) --no-print-directory install-dev
	@$(MAKE) --no-print-directory submodule
	@echo "Listo. Activa el entorno con: source $(VENV)/bin/activate"

info: ## Muestra versiones, GPU y disponibilidad de ffmpeg
	@$(PYTHON) -c "import sys, platform; print('python  ', sys.version.split()[0]); print('plataforma', platform.platform())"
	@$(PYTHON) -c "import torch; print('torch   ', torch.__version__); print('cuda    ', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>/dev/null || echo "torch    no instalado"
	@ffmpeg -version 2>/dev/null | head -n 1 || echo "ffmpeg   no instalado"

# =============================================================================
##@ Modelos (HuggingFace)
# =============================================================================

download-model: ## Descarga checkpoints de un repo HF (REPO=, FILES="a b", DEST=ckpts)
	@echo "Descargando de $(REPO):"
	@echo "  $(FILES)"
	@mkdir -p $(DEST)
	$(HF_CLI) download $(REPO) $(FILES) --local-dir $(DEST)
	@echo "Guardado en $(DEST)/ (rutas relativas al repo)"
	@# Ojo con los finetunes de la comunidad: algunos nombran el vocab como config.json

hf-list: ## Lista los ficheros de un repo de HuggingFace (REPO=usuario/repo)
	@curl -fsSL "https://huggingface.co/api/models/$(REPO)" \
		| $(PYTHON) -c 'import json, sys; print("\n".join(sorted(s["rfilename"] for s in json.load(sys.stdin).get("siblings", []))))'

# =============================================================================
##@ Calidad de código
# =============================================================================

lint: ## Comprueba el código con ruff (sin modificar)
	$(PYTHON) -m ruff check $(RUFF_PATHS)

format: ## Formatea y ordena imports con ruff
	$(PYTHON) -m ruff check --select I --fix $(RUFF_PATHS)
	$(PYTHON) -m ruff format $(RUFF_PATHS)

check: ## Ejecuta todos los hooks de pre-commit sobre el repositorio completo
	$(PYTHON) -m pre_commit run --all-files

test: ## Ejecuta los tests con pytest (TEST_ARGS="-k ..." para filtrar)
	$(PYTHON) -m pytest $(TEST_ARGS)

test-cov: ## Tests con cobertura de f5_tts
	$(PYTHON) -m pytest --cov=f5_tts --cov-report=term-missing $(TEST_ARGS)

# =============================================================================
##@ Inferencia
# =============================================================================

infer-gradio: ## Lanza la interfaz web de inferencia (PORT, HOST, SHARE=1)
	$(INFER_GRADIO) --port $(PORT) --host $(HOST) $(SHARE_ARG)

infer-cli: ## Inferencia por CLI (TOML=ruta para otro fichero; MODEL/CKPT/VOCAB/MODEL_CFG)
	$(INFER_CLI) $(if $(TOML),-c $(TOML),)

infer-multi: ## Inferencia multi-voz con el ejemplo story.toml
	$(INFER_CLI) -c src/f5_tts/infer/examples/multi/story.toml

infer-custom: ## Inferencia puntual: REF_AUDIO=... GEN_TEXT="..." [REF_TEXT=...] [MODEL=...] [CKPT=...] [VOCAB=...] [MODEL_CFG=...]
	@test -n "$(REF_AUDIO)" || { echo 'Uso: make infer-custom REF_AUDIO=ruta.wav REF_TEXT="texto referencia" GEN_TEXT="texto a generar"'; exit 1; }
	@test -n "$(GEN_TEXT)" || { echo 'Falta GEN_TEXT="texto a generar"'; exit 1; }
	$(INFER_CLI) --model $(MODEL) $(CKPT_ARG) $(VOCAB_ARG) $(MODEL_CFG_ARG) \
		--ref_audio "$(REF_AUDIO)" \
		--ref_text "$(REF_TEXT)" \
		--gen_text "$(GEN_TEXT)"

serve: ## Arranca el servidor de inferencia vía socket (SRV_HOST, SRV_PORT; el config se deriva de MODEL)
	$(PYTHON) src/f5_tts/socket_server.py --host $(SRV_HOST) --port $(SRV_PORT) --model $(MODEL) $(CKPT_ARG)

# =============================================================================
##@ Entrenamiento
# =============================================================================

accelerate-config: ## Configura accelerate (~/.cache/huggingface/accelerate)
	$(ACCELERATE) config

train: ## Entrena con Hydra (CONFIG=F5TTS_v1_Base.yaml, ARGS="++datasets.batch_size_per_gpu=19200")
	$(ACCELERATE) launch src/f5_tts/train/train.py --config-name $(CONFIG) $(ARGS)

finetune: ## Finetune por CLI (DATASET, PRETRAIN, EXP_NAME, EPOCHS, TOKENIZER)
	@test -n "$(PRETRAIN)" || { echo 'Uso: make finetune DATASET=mi_dataset PRETRAIN=ckpts/model.pt [EXP_NAME=...]'; exit 1; }
	$(ACCELERATE) launch src/f5_tts/train/finetune_cli.py \
		--exp_name $(EXP_NAME) \
		--dataset_name $(DATASET) \
		--finetune \
		--pretrain "$(PRETRAIN)" \
		--tokenizer $(TOKENIZER) \
		--epochs $(EPOCHS) \
		$(ARGS)

finetune-gradio: ## Lanza la interfaz web de finetuning (PORT_FT, HOST, SHARE=1)
	$(FINETUNE_GRADIO) --port $(PORT_FT) --host $(HOST) $(SHARE_ARG)

# =============================================================================
##@ Datasets
# =============================================================================

prepare-csv: ## Crea un dataset desde CSV: CSV=metadata.csv OUT=data/mi_dataset
	@test -n "$(CSV)" -a -n "$(OUT)" || { echo 'Uso: make prepare-csv CSV=metadata.csv OUT=data/mi_dataset'; exit 1; }
	$(PYTHON) src/f5_tts/train/datasets/prepare_csv_wavs.py "$(CSV)" "$(OUT)"

prepare-ljspeech: ## Prepara LJSpeech (edita las rutas al inicio del script)
	@echo "Revisa los paths de origen en src/f5_tts/train/datasets/prepare_ljspeech.py"
	$(PYTHON) src/f5_tts/train/datasets/prepare_ljspeech.py

prepare-libritts: ## Prepara LibriTTS (edita las rutas al inicio del script)
	@echo "Revisa los paths de origen en src/f5_tts/train/datasets/prepare_libritts.py"
	$(PYTHON) src/f5_tts/train/datasets/prepare_libritts.py

prepare-emilia: ## Prepara Emilia (edita las rutas al inicio del script)
	@echo "Revisa los paths de origen en src/f5_tts/train/datasets/prepare_emilia.py"
	$(PYTHON) src/f5_tts/train/datasets/prepare_emilia.py

prepare-wenetspeech: ## Prepara WenetSpeech4TTS (edita las rutas al inicio del script)
	@echo "Revisa los paths de origen en src/f5_tts/train/datasets/prepare_wenetspeech4tts.py"
	$(PYTHON) src/f5_tts/train/datasets/prepare_wenetspeech4tts.py

# =============================================================================
##@ Evaluación
# =============================================================================

eval-infer: ## Solo genera las muestras de evaluación (MODEL_NAME, SEEDS, CKPTSTEPS, TASKS, GPUS, OFFLINE=1)
	$(EVAL_ENV) bash src/f5_tts/eval/eval_infer_batch.sh --infer-only

eval-all: ## Pipeline completo: inferencia + WER/SIM/UTMOS (mismas variables que eval-infer)
	$(EVAL_ENV) bash src/f5_tts/eval/eval_infer_batch.sh

eval-wer: ## WER sobre GEN_WAV_DIR (EVAL_LANG=en|zh, GPUS=[0,1])
	$(PYTHON) src/f5_tts/eval/eval_seedtts_testset.py -e wer -l $(EVAL_LANG) -g "$(GEN_WAV_DIR)" -n "$(GPUS)"

eval-sim: ## SIM sobre GEN_WAV_DIR (EVAL_LANG=en|zh, GPUS=[0,1])
	$(PYTHON) src/f5_tts/eval/eval_seedtts_testset.py -e sim -l $(EVAL_LANG) -g "$(GEN_WAV_DIR)" -n "$(GPUS)"

eval-utmos: ## UTMOS sobre GEN_WAV_DIR
	$(PYTHON) src/f5_tts/eval/eval_utmos.py --audio_dir "$(GEN_WAV_DIR)"

# =============================================================================
##@ Docker
# =============================================================================

docker-build: ## Construye la imagen (IMAGE=f5tts:v1, PORT)
	docker build --build-arg PORT=$(PORT) -t $(IMAGE) .

docker-run: ## Ejecuta el contenedor en modo interactivo (PORT, HOST_PORT, HF_CACHE_VOL)
	docker run --rm -it --gpus=all $(ENV_FILE) \
		--mount 'type=volume,source=$(HF_CACHE_VOL),target=/root/.cache/huggingface/hub/' \
		-p $(HOST_PORT):$(PORT) $(IMAGE) bash

docker-gradio: ## Ejecuta el contenedor sirviendo la UI en 0.0.0.0 (PORT, HOST_PORT, .env)
	docker run --rm -it --gpus=all $(ENV_FILE) \
		--mount 'type=volume,source=$(HF_CACHE_VOL),target=/root/.cache/huggingface/hub/' \
		-p $(HOST_PORT):$(PORT) -e PORT=$(PORT) $(IMAGE) \
		f5-tts_infer-gradio --host 0.0.0.0 --port $(PORT)

# =============================================================================
##@ Limpieza
# =============================================================================

clean: ## Elimina cachés de Python y de ruff
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .ruff_cache wandb

distclean: clean ## Además borra .venv y artefactos de build
	rm -rf $(VENV) build dist *.egg-info src/*.egg-info
