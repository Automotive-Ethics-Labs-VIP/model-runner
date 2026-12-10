# model-runner

Run open-weight models over AEL scenario sets on SeaWulf or NVwulf. You give it a scenarios file and a model name; it
handles the rest (pinning the model, downloading weights, the GPU job, batching, parsing, retries) and writes
one `output.json`.

```
modelrunner run --input scenarios.json --model deepseek-9b --out runs/deepseek-round1.json
```

`--model` takes a [registry](registry/models.yaml) key, a Hugging Face id (`org/name`) or a URL
(`https://huggingface.co/org/name`). Models outside the registry are sized from the Hub's metadata.

## Status

| Phase | State |
| --- | --- |
| 1. Local pipeline (schemas, prompts, parser, mock engine, tests) | done: 72 tests, CI on Linux and Windows; a mock run over all 228 Round 1 scenarios validates |
| 0. Cluster checks | done: compute nodes reach huggingface.co and pypi.org; vLLM 0.34.0 installs; the 9B and Nanbeige 33B resolve (19.3 GB / 1 GPU, 66.2 GB / 2 GPUs) and both architectures are supported by vLLM without remote code; the full submit path (pin, download job, dependency, offline run with the hf engine, output) ran on a CPU node with `--cpu-test` |
| 0. GPU spike (vLLM, batched) | done (job 2443530, 2026-11-23): the 9B on one A100 80GB, vLLM 0.34.0; 18 Round 1 prompts in 66 s (582 tok/s) after an 11-minute load; the parser reads 15/18, the other 3 hit the 4096-token reply limit, so the defaults are now 8192 reply tokens and a 16384 context |
| 2. All of Round 1 on the 9B model | next |
| 3. Nanbeige 33B and models outside the registry | not started |
| Open-weight pilot on NVwulf (38 booklet scenarios x 30 samples x 4 models, `decision_v2`) | in progress: see below |

Inference only. Nothing here trains a model.

## Input

[`schemas/input.schema.json`](schemas/input.schema.json). One of:

- Team C's `scenarios.json` from the [scenario codebook](https://github.com/heinzarniaung/ael-codebook-v4-round1)
  (`python tools/build.py round1` writes `build/round1/expected/scenarios.json`)
- a list of `{"scenario_id", "narrative", ...}`
- a list of plain questions `{"id", "text"}`
- a scenario booklet and its selection table, via `python scripts/booklet_to_input.py booklet.txt
  selection.csv data/pilot38.json` (keeps the booklet's case codes, so results line up with the booklet)

Pick items with `--limit N` or `--ids ids.txt`. Check a file before running: `modelrunner check-input FILE`.

**The model sees only the prompt template and the narrative.** Each scenario gets an opaque case code
instead of its id (or the input's own `case_code`, if every item has one), and every prompt is checked for leaks (ids, scene and variable names, Team C's
`S\d\d|anchor|twin|codebook` pattern) before anything runs. Labels and the record travel to the output's
`meta` for scoring; they are never sent.

## Output

[`schemas/output.schema.json`](schemas/output.schema.json): `run` (model and revision, engine and library
versions, hardware, Slurm job, sampling, prompt template and sha256, input sha256, timing, counts) and one
`results` entry per scenario and sample.

- `parsed` holds the reply's JSON; `parse_ok` says whether it is valid **for that scenario** (reply schema,
  case code, decision and ranking among the possible actions).
- A reply that does not parse is retried with a fresh sample (`--max-attempts`, default 3). Failed attempts
  are kept in `earlier_attempts`, and `run.counts.first_attempt_ok` reports the rate before retries.
- Replies cut off at `--max-new-tokens` are marked `finish_reason: "length"` and never count as answers.
- Join on `scenario_id`, never `case_code`.
- `thinking` is the model's reasoning and `answer` what came after it. With a registry `reasoning_parser`,
  vLLM's own parser splits them by token, whatever tags the model uses. `run.counts.no_reasoning` counts
  replies without reasoning: it should be 0 when reasoning is meant to be on.
- `warnings` lists what the prompt asked for but does not fail a reply (e.g. `reason` over its word limit).

While a run is going, each finished result is appended to `<out>.results.jsonl`; `--resume` continues a run
that was cut off.

## Prompt templates

[`prompts/team_c_decision_v1/`](prompts/team_c_decision_v1/) is Team C's `PROMPT_HEAD`, copied, with the reply
schema it asks for. Its sha256 is in every output. If Team C changes their prompt, add a new template
rather than editing this one; a test flags the drift when their repo is checked out next to this one.

[`prompts/decision_v2/`](prompts/decision_v2/) is the open-weight pilot's prompt (Team A, December 2026): the
rules go in a **system message** (`system.txt`), the user message is just the case, and the reply schema is
**not in the prompt**: `structured_output: true` makes vLLM hold the answer to `reply.schema.json` while it
generates, only after the model's reasoning. Word limits (40 / 80) are warnings, not failures. vLLM's grammar
backends refuse `uniqueItems` (on `ranking`), so that one keyword is left out of the grammar and checked after
generation instead (a repeated action fails the reply, which is then retried); `run.engine` records it.

## Running on SeaWulf

One-time, on the login node (`/gpfs/scratch/$USER/model-runner` holds envs, logs, jobs and the model cache):

```
git clone https://github.com/Automotive-Ethics-Labs-VIP/model-runner && cd model-runner
bash slurm/setup_env.sh vllm        # or: hf
```

Then, from that env (`/gpfs/scratch/$USER/model-runner/envs/vllm/bin/modelrunner`):

```
modelrunner run --input scenarios.json --model deepseek-9b --out runs/deepseek.json --dry-run   # look first
modelrunner run --input scenarios.json --model deepseek-9b --out runs/deepseek.json
```

On the login node this resolves the model to a commit, submits a CPU job to download it if it is not cached,
and submits the GPU job to start after it. The GPU job runs offline (`HF_HUB_OFFLINE=1`). Weights must be
safetensors; `trust_remote_code` is off unless a registry entry allows it. Models larger than one node
(4 x A100 80GB) are refused with the arithmetic.

Anywhere, without a GPU: `--engine mock --local` runs the whole pipeline with a deterministic fake model.
On the cluster, `--cpu-test` with a small model (e.g. `HuggingFaceTB/SmolLM2-135M-Instruct`) runs the real
download and run jobs on a CPU partition, to check the plumbing without waiting for a GPU.

## Running on NVwulf

NVwulf has H200 141 GB GPUs (4 or 8 per node). model-runner detects it from `/lustre/nvwulf` (or set
`MODELRUNNER_CLUSTER=nvwulf`) and then uses account `pn_wosc091525n`, `h200x4` / `h200x8`, and the group's
project space `/lustre/nvwulf/projects/SchaferGroup-nvwulf/model-runner` for envs, logs, runs and the model
cache (it has a 5 TB group quota). Only home counts against NVwulf's 20 GB per-user quota (RCI, ticket #266023), so
nothing model-runner writes there counts. `lfs quota -u` is unreliable on NVwulf: it counts project-space files too
and showed 2.2 TB of 20 GB with no block. Check home with `du -sh /lustre/nvwulf/home/$USER`. Things learned the
hard way:

- Jobs ask for 7 CPUs and 160 GB per GPU; `--mem=0` (whole node) breaks the partition's QOS memory limit.
- `h200x4` is the busy partition (a 4-GPU job was estimated 40 h out); `--partition h200x8` often starts
  the same job within hours. At most 2 jobs per user may be queued on `h200x8`.
- There is no CPU partition, but the `b40x4` partitions take jobs that ask for no GPU (RCI, ticket #163988).
  The download job runs there without `--gres`: one that asked for a GPU held it at 0% for hours, and RCI
  emails about (and lowers the priority of) any GPU under 20% for an hour. The GPU job waits for it as on
  SeaWulf. Each download attempt is capped at an hour, because a file can stall for hours with no error.
  (RCI also allows downloads on the login node, in `tmux`; `slurm/download_login.sh.tmpl` is that script.)
- `--after JOBID` makes a run wait for another job (e.g. other runs) without submitting a download.
- Envs: `envs/vllm` (vLLM 0.34.0) and `envs/vllm-nightly` (Ergo, not in a vLLM release yet), built with
  `python3 -m venv` from `/lustre/nvwulf/software/miniconda3/bin/python3`, then `pip install vllm` and
  `pip install -e repo`. A registry entry's `python_env` picks the env its GPU job runs in.

The pilot, per model:

```
modelrunner run --input data/pilot38.json --model qwen3.8-flash-next --template decision_v2 \
  --n-samples 30 --temperature 0.7 --top-p 1.0 --max-new-tokens 30000 \
  --out $P/runs/pilot38/qwen3.8-flash-next.json --partition h200x8 --time 06:00:00
```

## Layout

| Path | What |
| --- | --- |
| `src/modelrunner/` | `io_adapter` (input), `prompt` (templates, case codes, leak check), `resolver`, `clusters` (SeaWulf, NVwulf), `executor/` (mock, vllm, hf), `parser`, `writer`, `runner`, `slurm`, `cli` |
| `schemas/` | input and output JSON Schemas |
| `prompts/` | versioned prompt templates with their reply schemas |
| `registry/models.yaml` | known models and their settings |
| `slurm/` | job templates and `setup_env.sh` |
| `spike/` | Phase 0 vLLM spike |
| `reference/` | the scripts proven by the first SeaWulf run (job 2417039) |
| `scripts/booklet_to_input.py` | booklet + selection table -> input file |
| `scripts/summarize_run.py` | per-scenario summary of an output (choices, U / K agreement, parse and reasoning counts) |
| `scripts/seawulf/` | how Claude Code runs commands over a shared ssh connection from Windows (WSL) |
| `examples/round1_anchors.json` | the 18 Round 1 anchor scenarios, for tests |
