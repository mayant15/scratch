# One image for every CPU-side step: step 0 (analysis), B (tsc retry loop against the vLLM server), C (OpenCode).
# Build from type-constraining-vs-agent/:   docker build -f docker/Dockerfile -t tcva:latest .
# Secrets are never baked in: pass them at run time with --env-file (see DEPENDENCIES.md).

# REGISTRY: Docker Hub by default; pass --build-arg REGISTRY=mirror.gcr.io/library/ if Docker Hub rate-limits (HTTP 429).
ARG REGISTRY=docker.io/library/
# Node 20.16.0 = the version the artifact's setup_env.sh installs.
FROM ${REGISTRY}node:20.16.0-bookworm-slim AS node

FROM ${REGISTRY}python:3.11-slim-bookworm

ARG ARTIFACT_REPO=https://github.com/eth-sri/type-constrained-code-generation.git
ARG ARTIFACT_COMMIT=3486122b3e980006d0f848cde1ea3d424e19dd42
ARG OPENCODE_VERSION=2.5.1
# Chat templates for B (rendered locally). unsloth/gemma-2-27b-it is a public mirror of the gated google/gemma-2-27b-it
# tokenizer; its rendered prompts match all 1,564 shipped Gemma 2 27B HumanEval draws byte for byte.
ARG TOKENIZERS="Qwen/Qwen2.5-32B-Instruct unsloth/gemma-2-27b-it"

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates jq curl ripgrep tini \
 && rm -rf /var/lib/apt/lists/*

# Node + npm from the official image (same glibc/Debian base).
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && node --version && npm --version

# OpenCode CLI (Run C), pinned.
RUN npm install -g "@opencode/cli@${OPENCODE_VERSION}" && opencode --version

# Pinned tsc for the compile check, installed outside the project tree so tsc sees no @types.
WORKDIR /opt/tsc
COPY package.json ./
RUN npm install --no-audit --no-fund && ln -s /opt/tsc/node_modules/.bin/tsc /usr/local/bin/tsc && tsc --version

# Python deps (no torch).
# requirements.lock = exact pins (pip freeze of a build from requirements.txt); regenerate it when requirements.txt changes.
COPY docker/requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir -r /tmp/requirements.lock && pip freeze > /opt/pip-freeze.txt

# Artifact at the pinned commit: prompts, util.py, results_paper/, repair + translation datasets. Read-only use.
RUN git init -q /opt/artifact \
 && git -C /opt/artifact fetch -q --depth 1 "${ARTIFACT_REPO}" "${ARTIFACT_COMMIT}" \
 && git -C /opt/artifact checkout -q FETCH_HEAD \
 && rm -rf /opt/artifact/.git
ENV ARTIFACT_DIR=/opt/artifact

# Bake the tokenizer and the benchmark (as /opt/data/humaneval-ts.jsonl) into the image: no Hugging Face access at run time.
ENV HF_HOME=/opt/hf DATA_DIR=/opt/data
RUN mkdir -p /opt/data
RUN python - <<EOF
from transformers import AutoTokenizer
from datasets import load_dataset
for name in "${TOKENIZERS}".split():
    tok = AutoTokenizer.from_pretrained(name)
    print("tokenizer", name, type(tok).__name__, len(tok))
ds = load_dataset("nuprl/MultiPL-E", "humaneval-ts")["test"]
assert len(ds) == 159, len(ds)
ds.to_json("/opt/data/humaneval-ts.jsonl")
print("humaneval-ts", len(ds), ds.column_names)
EOF
ENV HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Unprivileged user: OpenCode sessions run shell commands.
RUN useradd -m -u 1000 runner && mkdir -p /work && chown runner /work && chmod -R a+rX /opt
USER runner
WORKDIR /work
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash"]
