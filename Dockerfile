FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0

ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=${USER_UID}

ENV DEBIAN_FRONTEND=noninteractive 

# Ensure /tmp is present and writable so apt and other tools can use it
RUN mkdir -p /tmp && chmod 1777 /tmp

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
    sudo \
    python3-pip \
    libopenblas-dev \
    git \
    curl \
    wget \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid ${USER_GID} ${USERNAME} \
 && useradd --uid ${USER_UID} --gid ${USER_GID} --create-home --shell /bin/bash ${USERNAME} \
 && usermod -aG sudo ${USERNAME} \
 && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/99-${USERNAME} \
 && chmod 0440 /etc/sudoers.d/99-${USERNAME}

USER ${USERNAME}

RUN python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url=https://pypi.jetson-ai-lab.io/jp6/cu126
RUN python -m pip install huggingface_hub iopath einops timm triton pycocotools psutil \
   ftfy regex