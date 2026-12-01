FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

USER root

ARG DEBIAN_FRONTEND=noninteractive

LABEL github_repo="https://github.com/SWivid/F5-TTS"

RUN set -x \
    && apt-get update \
    && apt-get -y install wget curl man git less openssl libssl-dev unzip unar build-essential aria2 tmux vim \
    && apt-get install -y openssh-server sox libsox-fmt-all libsox-fmt-mp3 libsndfile1-dev ffmpeg \
    && apt-get install -y librdmacm1 libibumad3 librdmacm-dev libibverbs1 libibverbs-dev ibverbs-utils ibverbs-providers \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean
    
WORKDIR /workspace

RUN git clone https://github.com/SWivid/F5-TTS.git \
    && cd F5-TTS \
    && git submodule update --init --recursive \
    && pip install -e . --no-cache-dir \
        "torch==2.8.0" \
        "torchaudio==2.8.0" \
        "torchcodec==0.7.0"

ENV SHELL=/bin/bash

VOLUME /root/.cache/huggingface/hub/

# Puerto interno de la interfaz web. Se puede fijar en tiempo de build con
# --build-arg PORT=... o en tiempo de ejecución con -e PORT=... / --env-file .env
ARG PORT=7860
ENV PORT=${PORT}
EXPOSE ${PORT}

WORKDIR /workspace/F5-TTS

CMD ["/bin/sh", "-c", "exec f5-tts_infer-gradio --host 0.0.0.0 --port \"${PORT}\""]
