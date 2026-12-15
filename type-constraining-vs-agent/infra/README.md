# Infra: running jobs on svivum-1..10

Run these scripts from a **controller**: your workstation or one of the VMs. It needs bash ≥ 4.4, ssh, rsync, awk and
git, plus key-based ssh to every host in `hosts.txt`. Each VM needs Docker, rsync, flock, timeout, setsid, GNU xargs
and curl; `00_probe.sh` checks for them. Image contents are listed in `../DEPENDENCIES.md`.

| Script | What it does |
|---|---|
| `00_probe.sh` | Read-only. CPU, RAM, disk, host tools, Docker, image ID and `tsc` version, reachability of opencode.ai (and, given a URL argument, the vLLM server's `/models`) from inside the container, and the secrets file (key names only, never values). |
| `10_setup.sh [--no-build] [--sync-only]` | Idempotent. Copies the code to `~/tcva/repo` on every VM, builds the image on the first host, copies it (`docker save \| docker load`) where the image ID differs, and checks `tsc` accepts a valid program and rejects an invalid one. |
| `20_dispatch.sh experiments/NAME.env` | Builds the job list inside the image and drops jobs already done on any VM. Shards the rest by problem, so all seeds of a problem go to one VM, and starts one background worker per VM. Run it again to resume: done jobs are skipped and failed ones retried. It refuses while a worker for that experiment is still running. |
| `90_status.sh NAME` | Per VM: running or idle, shard size, done, failed, live containers, retries. |
| `30_collect.sh NAME` | Copies `runs/NAME` from every VM to `../state/NAME/hosts/HOST/` and merges the results into `../state/NAME/results.jsonl` (one line per job). Safe to run while jobs are running. |
| `99_stop.sh NAME` | Kills the workers and their containers. Results and markers are kept. |
| `worker.sh` | Runs on the VM; started by dispatch. |
| `make_jobs.py` | Writes the job list as `job_id, family, key, seed` (run inside the image). |

## Jobs and runners

A job is (family, problem, seed). Each job runs in a **fresh container** with a timeout, up to `MAX_TRIES` attempts
with exponential backoff, at `PARALLEL` jobs per VM. An experiment is a file in `experiments/` (see `smoke.env` for
every setting). The runner is a command inside the image, called as
`RUNNER --job-id ID --family F --key K --seed S --out PATH`.

- It writes exactly one JSON object to `PATH`, atomically.
- It exits 0 once the job is complete, even when the program does not compile: that is a result.
- It exits non-zero only when the job should be retried, e.g. an API error or a rate limit.

`runners/smoke.py` is the reference runner. The B and C runners will follow the same contract.

## First run on the VMs

```bash
infra/00_probe.sh
```

```bash
infra/10_setup.sh
```

If Docker Hub rate-limits the build:

```bash
TCVA_REGISTRY=mirror.gcr.io/library/ infra/10_setup.sh
```

Smoke test: re-check 2,440 shipped programs (synth and translate: 159 × 4 seeds each; repair: 292 × 4) with each
VM's `tsc`. No API calls and no secrets.

```bash
infra/20_dispatch.sh infra/experiments/smoke.env
```

```bash
infra/90_status.sh smoke
```

```bash
infra/30_collect.sh smoke
```

Every line of `state/smoke/results.jsonl` should have `"agree": true`:

```bash
grep -c '"agree": false' state/smoke/results.jsonl
```

## Settings (environment variables)

| Variable | Default | |
|---|---|---|
| `TCVA_HOSTS` | lines of `hosts.txt` | e.g. `TCVA_HOSTS="svivum-1 svivum-2"` for a subset |
| `TCVA_DOCKER` | `docker` | `"sudo docker"` if your user is not in the docker group |
| `TCVA_REMOTE_ROOT` | `tcva` (relative to the remote `$HOME`) | `%h` is replaced by the host name |
| `TCVA_SECRETS_FILE` | `.config/tcva/secrets.env` (relative to the remote `$HOME`) | passed with `--env-file` only when `NEEDS_SECRETS=1` |
| `TCVA_REGISTRY` | `docker.io/library/` | base-image registry |
| `TCVA_BUILD_HOST` | first host | |
| `TCVA_SSH_OPTS` | `BatchMode`, 10 s connect timeout | |

## If a VM dies

Remove it from `hosts.txt` (or set `TCVA_HOSTS`) and re-run `20_dispatch.sh`. Its unfinished jobs, **and its finished
ones**, are re-queued on the other VMs, because the dispatcher cannot see its done markers. `30_collect.sh` keeps one
result per job if the VM comes back.

## Tested (2026-12-15)

Tested over real ssh against two fake hosts on one machine, each with its own remote root:

- probe;
- setup, both build and `--no-build`;
- the `save | load` pipe;
- dispatch of 136 jobs with a simulated transient failure on every 5th job: 29 retries, 0 failed;
- refusal to dispatch while workers run;
- stop mid-run, then resume on one host: 344/344 unique results, all agree;
- resume with nothing left to do.

`shellcheck` is clean. Not yet run on the real VMs.
