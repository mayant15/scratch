# Run A: the paper's artifact (constrained and unconstrained decoding), unmodified, at the pinned commit.
# GPU build (default):  docker build -f a/Dockerfile -t tcva-a:cu124 .
# CPU build (tests only, tiny models):  docker build -f a/Dockerfile --build-arg TORCH_VARIANT=cpu -t tcva-a:cpu .
# Run with a/run_a_host.sh, which needs the NVIDIA container toolkit (docker run --gpus all) for the GPU image.
# Versions follow the artifact's setup_env.sh (early 2025): torch 2.5.1 + CUDA 12.4, flash-attn 2.7.3, Node 20.16.0,
# TypeScript 5.7.2, transformers at the git revision pinned in its pyproject.toml.

ARG REGISTRY=docker.io/library/
FROM ${REGISTRY}node:20.16.0-bookworm-slim AS node

FROM ${REGISTRY}python:3.11-slim-bookworm

ARG TORCH_VARIANT=cu124
ARG TORCH_VERSION=2.5.1
ARG FLASH_ATTN_WHEEL=https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
ARG RUST_TOOLCHAIN=1.83.0
ARG ARTIFACT_REPO=https://github.com/eth-sri/type-constrained-code-generation.git
ARG ARTIFACT_COMMIT=3486122b3e980006d0f848cde1ea3d424e19dd42

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates curl build-essential pkg-config tini \
 && rm -rf /var/lib/apt/lists/*

# Node + tsc: the artifact runs `npx tsc` (global install, as in its setup_env.sh).
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && npm install -g typescript@5.7.2 && tsc --version

# torch first, from the variant's index, so the artifact's dependencies (accelerate) do not pull another build.
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" \
 && if [ "${TORCH_VARIANT}" != cpu ] && [ -n "${FLASH_ATTN_WHEEL}" ]; then pip install --no-cache-dir "${FLASH_ATTN_WHEEL}"; fi

# Rust, for the artifact's syntax pre-check binary (ts_parser).
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}"

# The artifact at the pinned commit, installed as in setup_env.sh (pip install -e . ; cargo build --release).
COPY a/constraints.txt /opt/constraints.txt
ENV PIP_CONSTRAINT=/opt/constraints.txt
RUN git init -q /opt/artifact \
 && git -C /opt/artifact fetch -q --depth 1 "${ARTIFACT_REPO}" "${ARTIFACT_COMMIT}" \
 && git -C /opt/artifact checkout -q FETCH_HEAD \
 && pip install --no-cache-dir -e /opt/artifact \
 && cd /opt/artifact/ts_parser && cargo build --release -q && ls -l target/release/ts_parser \
 && pip freeze > /opt/pip-freeze.txt
ENV ARTIFACT_DIR=/opt/artifact HF_HOME=/hf

COPY a/run_a.sh /usr/local/bin/run_a.sh
RUN chmod 755 /usr/local/bin/run_a.sh
WORKDIR /opt/artifact/experiments/main
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["run_a.sh"]
