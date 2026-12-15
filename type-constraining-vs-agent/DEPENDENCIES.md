# Environment dependencies (svivum-1..10)

All experiment dependencies live in one Docker image, `tcva` (built from `docker/Dockerfile`).
The VMs need only Docker. Built and smoke-tested on 2026-12-15 (see "Verified" below).

## On each VM (host)

| Need | Why |
|---|---|
| Docker Engine ≥ 24 with BuildKit (default since 23) | build/run the image; the Dockerfile uses a heredoc `RUN` |
| ~3 GB free disk per image copy (image: 2.7 GB on disk, 690 MB compressed) | Python + Node + OpenCode + tokenizer + artifact |
| Outbound HTTPS **at run time**: `opencode.ai` (C, OpenCode Go), and the GPU machine's vLLM server, port 8000 (B; C with the vllm backend) | the only network the experiments use |
| Outbound HTTPS **at build time only**: Docker Hub (or `mirror.gcr.io`), `deb.debian.org`, `registry.npmjs.org`, `pypi.org`/`files.pythonhosted.org`, `github.com`, `huggingface.co` | not needed on VMs that `docker load` a prebuilt image |
| `rsync`, `flock`, `timeout`, `setsid`, GNU `xargs`, `curl` (Debian/Ubuntu: `rsync util-linux coreutils findutils curl`) | job workers (`infra/worker.sh`); `infra/00_probe.sh` checks them |
| key-based `ssh` from the controller (your workstation or one VM) to every VM; controller has bash ≥ 4.4, ssh, rsync, awk, git | `infra/*.sh` |

Nothing else goes on the host: no Python, Node, `tsc`, torch, CUDA or Rust. Day-to-day use: `infra/README.md`.

## Inside the image

| Component | Version | Used by | Notes |
|---|---|---|---|
| Debian bookworm (python:3.11-slim-bookworm) | Python 3.11 | all | artifact requires `python ^3.11` |
| Node.js | 20.16.0 | `tsc`, OpenCode | same as the artifact's `setup_env.sh` |
| TypeScript (`tsc`) | 5.7.2, at `/opt/tsc`, on `PATH` | compile check (all arms) | artifact asks for `^5.7.2`. Flags: `--lib es2024 --target es2024 --strict` |
| `@types/node` | **not installed** | — | parity check: `tsc` alone agrees with all shipped verdicts (922/922 syntax errors, 200/200 compiling, 200/200 type errors) |
| OpenCode CLI (`@opencode/cli`, the 2.x line) | 2.5.1 (latest, 2026-12-09) | C | `opencode run --standalone -m provider/model --format json`, run in the workspace (2.x has no `--dir`) |
| Python packages | exact pins in `docker/requirements.lock` (top level in `docker/requirements.txt`) | B, analysis | transformers 5.27.1 + jinja2 (tokenizer and chat template only), datasets 3.6.0, huggingface_hub, openai (OpenRouter client), attrs (artifact `util.py`), fire, tqdm |
| Tokenizers: Qwen2.5-32B-Instruct, Gemma 2 27B (public mirror `unsloth/gemma-2-27b-it`) | baked in `HF_HOME=/opt/hf` | B (local chat template) | `HF_HUB_OFFLINE=1`: no Hugging Face at run time. Mirror verified: prompts match all 1,564 shipped Gemma 2 27B draws byte for byte |
| HumanEval-TS (MultiPL-E `humaneval-ts`, test) | `/opt/data/humaneval-ts.jsonl`, 159 problems | B, C | names and prompts identical to the shipped results (159/159) |
| Artifact repo | commit `3486122b3e98…`, `/opt/artifact` (`$ARTIFACT_DIR`) | all | prompts, `util.py`, `results_paper/`, repair + translation datasets; read-only |
| git, jq, curl, ripgrep, tini | Debian | OpenCode tools, scripts | |

Deliberately **absent**: torch, CUDA, flash-attn, accelerate, Rust/`ts_parser`. These are needed only to re-run A,
which is postponed. The Rust syntax pre-check is dropped (see the parity result above).
Without torch, `transformers` prints "PyTorch was not found": harmless.

The container runs as the unprivileged user `runner` (uid 1000), because OpenCode sessions execute shell commands.

## Build once, copy to all VMs

Build on one VM, then copy the identical image to the others. This gives the same bits everywhere and keeps
Docker Hub and Hugging Face out of the run.

```bash
cd type-constraining-vs-agent && docker build -f docker/Dockerfile -t tcva:latest .
```

If Docker Hub answers `429 Too Many Requests`, use the mirror:

```bash
docker build --build-arg REGISTRY=mirror.gcr.io/library/ -f docker/Dockerfile -t tcva:latest .
```

```bash
for i in $(seq 2 10); do docker save tcva:latest | gzip -1 | ssh "svivum-$i" 'gunzip | docker load'; done
```

```bash
for i in $(seq 1 10); do ssh "svivum-$i" 'docker run --rm --network none tcva:latest tsc --version'; done
```

## Secrets (never in the image, the repo or the command line)

On each VM, create a file readable only by you, for example `~/.config/tcva/secrets.env` (`chmod 600`), containing
`OPENCODE_API_KEY=…` (C, OpenCode Go) and `VLLM_API_KEY=…` (B and C-on-vLLM; the same random string as on the GPU
machine, whose server requires it). Pass it at run time:

```bash
docker run --rm --env-file ~/.config/tcva/secrets.env -v "$PWD/runs:/work/runs" tcva:latest <command>
```

`.dockerignore` excludes `*.env` and `.env*` so a key file in the build context never ends up in a layer.

## Verified (2026-12-15, in the image, `--network none`)

- Node v20.16.0, npm 10.8.1, `tsc` 5.7.2, `opencode` 2.5.1.
- `analysis/compile_at_k.py parity` with the image's `tsc`: 922/922, 30/30, 30/30 agree.
- `analysis/compile_at_k.py report` runs on `/opt/artifact/.../results_paper`.
- Qwen chat template renders offline; artifact `experiments.main.util` imports.
- `pip freeze` in the image is identical to `docker/requirements.lock`.

Not verified yet: `opencode.ai` and vLLM-server reachability from the VMs (step 1 `00_probe.sh`), and OpenCode
writing its state as uid 1000 inside a real session (C pilot).

## Run A image (GPU machine, not the VMs)

`a/Dockerfile` builds a separate image, `tcva-a`, around the unmodified artifact. Contents:
- Python 3.11;
- torch 2.5.1 + CUDA 12.4 (or CPU, for tests);
- flash-attn 2.7.3 (prebuilt wheel);
- Node 20.16.0 and `tsc` 5.7.2 (global, for the artifact's `npx tsc`);
- Rust 1.83.0 and the artifact's `ts_parser`;
- the artifact at the pinned commit, installed with `pip install -e`, with `a/constraints.txt` pinning
  pyarrow 18.1.0 (unpinned dependencies have drifted).

The host needs Docker and the NVIDIA container toolkit, ~80 GB of GPU memory for the 32–34B models in bf16, and
~70 GB of disk for weights. Gated models (Gemma 2) need `HF_TOKEN` in the secrets file. `serve/serve_vllm.sh`
(vllm/vllm-openai:v0.35.0, same host, not at the same time as A) serves Qwen2.5-32B-Instruct for B and C-on-vLLM;
it needs `VLLM_API_KEY` in that host's secrets file. The CPU variant was built and tested
here; the CUDA variant has not been built here (its wheel URLs were checked to exist).
