# STS2Net

Train a Transformer with PPO on solo Slay the Spire 2 runs through [Spire Mentor's Rust simulator](https://github.com/tfriedel/spire-mentor/tree/afe80c52af115e71fb256d9357bad2a326ea2c2d). The adapter pins **game v0.115.0**. The default training command starts **one Large generalist** that plays all six characters. No trained weights are bundled.

| Default experiment | Setting |
|---|---|
| Model | 26,097,793 parameters, width 512, 8 layers, 8 heads |
| Training decisions | 999,997,440 total, 166,666,240 per character |
| Curriculum | A0 to A10, degree-10 Bernstein blend over the entire budget |
| Reward | +0.01 per completed floor and +1 per run victory |
| Rollout | 32 groups × 6 lanes × 128 decisions, 40,690 updates |
| Primary evaluation | Greedy A10 win rate on held-out seeds |

Each player prompt counts as one training decision, including a prompt with only one legal action. The Transformer scores a variable number of actions. Identical cards in different hand slots keep separate entries. Reusing samples in PPO leaves the decision count unchanged.

Training tracks boss defeats as a metric. Clearing a boss floor earns the usual +0.01. The final floor and victory together earn **+1.01**.

The policy decides when to take rewards, reopen offers, cancel selections, reroll or end a turn. A greedy policy can loop indefinitely by opening and closing the same offer. The encoder still supplies [derived features](SPECIFICATION.md#inductive-bias), including damage previews and route statistics. The floor bonus and the order of difficulties also shape learning.

[Experiment specification](SPECIFICATION.md) · [한국어 상세 명세](docs/specification.ko.md) · [Compute budget](docs/budget.md) · [Related work](docs/related-work.md)

## Install

Use Python 3.11–3.13, [uv](https://docs.astral.sh/uv/), Git, a C linker and [rustup](https://rustup.rs/). Rustup reads the pinned toolchain from `rust-toolchain.toml`. The first build fetches the simulator from GitHub. The [build script](engine/build.rs) verifies the pinned core, copies it into the build directory and applies the [player input patch](engine/player-input.patch) there. The Cargo checkout stays unchanged. For a vendored build, set `STS2_CORE_SOURCE` to the matching `sts2-core` directory.

```bash
# CPU development and inference
uv sync --locked --extra cpu --extra dev
source .venv/bin/activate
sts2net info
pytest -q
```

For training on a Linux NVIDIA host with a CUDA 12.8-compatible driver, select the CUDA wheel instead.

```bash
uv sync --locked --extra cuda --extra dev
source .venv/bin/activate
sts2net info
```

The CPU and CUDA extras are mutually exclusive. Commands below use the activated environment. Use `maturin develop --release --locked` after editing Rust. Run `cargo test --lib --release --locked`, `cargo clippy --release --locked --all-targets -- -D warnings`, `ruff check python tests` and `ruff format --check python tests` for additional checks.

## Try the pipeline on CPU

Use a separate directory for smoke tests. This small run deliberately stops halfway, then resumes with the same schedule. The final evaluation plays one full game in each of the 66 character and difficulty combinations.

```bash
sts2net train --root runs/v0.115.0/smoke --size small --budget 384 --groups 1 \
  --horizon 32 --minibatch 96 --max-updates 1
sts2net train --root runs/v0.115.0/smoke --size small --budget 384 --groups 1 \
  --horizon 32 --minibatch 96 --resume
sts2net eval runs/v0.115.0/smoke/small/generalist/latest.pt --device cpu \
  --games 1 --out runs/v0.115.0/smoke/results.json
```

## Train one Large generalist

First measure throughput at the intended batch sizes. These commands use four visible GPUs on one machine. Each process owns its assigned games. PyTorch DistributedDataParallel synchronizes the policy updates. Each GPU collects eight complete groups per rollout. Global batches, budget and curriculum stay fixed. `--workers` and `--threads` apply **per process**. Adjust them to the host.

```bash
torchrun --standalone --nproc-per-node=4 -m sts2net bench \
  --device cuda --bf16 --size large --policy generalist \
  --groups 32 --horizon 128 --minibatch 256 --workers 4 --warmup 1 --updates 3
```

The benchmark is disposable. Use its aggregate `decisions_per_second` for time estimates. The following training example saves a checkpoint after two real updates, without changing the full-run interpolation. Remove `--max-updates 2` to start an uninterrupted run.

```bash
sts2net plan --root runs/v0.115.0/large-0 --seed 0 --bf16
torchrun --standalone --nproc-per-node=4 -m sts2net train \
  --device cuda --bf16 --size large --policy generalist \
  --root runs/v0.115.0/large-0 --seed 0 --workers 4 --max-updates 2
torchrun --standalone --nproc-per-node=4 -m sts2net train \
  --device cuda --bf16 --size large --policy generalist \
  --root runs/v0.115.0/large-0 --seed 0 --workers 4 --resume
```

For one GPU, replace the torchrun prefix through `-m sts2net` with `sts2net`. Use a fresh directory for each experiment. For multiple processes, the total groups, groups per rollout and global minibatch must all divide evenly among the processes. The optional `--bf16` uses mixed precision in the Transformer. Log probabilities, GAE and losses stay in float32.

### What gets saved

- `experiment.json` and `levels.npy` record one configuration and schedule for the whole comparison. The training seed and budget determine the schedule before the first decision.
- `large/generalist/metrics.jsonl` records cumulative decisions and Ascension counts. Each update also logs `rollout_decisions`, `single_option_decisions`, optimizer samples, completed floors, defeated bosses, wins and timing. Divide the sum of single-option counts by the sum of rollout counts for the fraction of prompts with one legal action. Throughput includes rollouts and optimization. Checkpoint I/O and evaluation add wall time.
- `large/generalist/latest.pt` is written atomically after the first update, every 50 updates by default and at a requested stop. It contains model and optimizer weights, reward coefficients, the schedule and position, and each process's random state and unfinished games. Replaying seeds and action histories must reproduce each observation digest, floor and boss counts and step count.

Resume with the same reward coefficients, build, options, process count, device type, PyTorch thread count and package versions. Start a fresh run directory for the `public-bags-v2/player-actions-v3` schema. Older checkpoints, including previous v0.115.0 models, require their original code for evaluation or resume. CUDA kernels may vary numerically. Evaluation can load a CUDA checkpoint on CPU.

## Evaluate and compare

```bash
sts2net eval runs/v0.115.0/large-0/large/generalist/latest.pt --device cpu \
  --games 100 --seed 42 --out runs/v0.115.0/large-0/generalist.json
```

Here `--games 100` means **100 held-out seeds per cell**, or 6,600 games for a generalist. A specialist plays only its 11 cells. Reports preserve every seed, outcome, decision count and completed floor count. There is no evaluation step limit. A greedy policy that repeats a cycle can keep a game open indefinitely. Reports count simulator errors separately from losses.

To compare with specialists, train and evaluate `ironclad`, `silent`, `defect`, `regent`, `necrobinder` and `fool` with the same root, size and settings. Change only `--policy` and the evaluation output name. Combine the seven evaluation reports for one model size and training seed.

```bash
sts2net compare runs/v0.115.0/large-0/{ironclad,silent,defect,regent,necrobinder,fool,generalist}.json \
  --out runs/v0.115.0/large-0/paired.json
```

Positive differences favor the specialist. The command checks final budgets and pairs by character, Ascension and held-out seed. Missing outcomes leave the affected comparison incomplete. Repeat for `small` and `medium` if running the full matrix.

## Simulator and scope

The Rust adapter gets player prompts from Spire Mentor’s solo `RunManager`. The shared actor and critic see the public observation and each legal action. The policy handles loot, potion management, rerolls, optional card transformations and Crystal Sphere clicks. See [which actions the policy controls](SPECIFICATION.md#which-actions-the-policy-controls) for details and engine limitations. No privileged tokens, future-intent forecasts, teacher logits, search or auxiliary losses are used. Simulation fidelity depends on the pinned upstream build. A new game version requires a verified engine upgrade and a fresh experiment.

Slay the Spire 2 belongs to Mega Crit. This research project is unaffiliated with Mega Crit. See Spire Mentor's [license](https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/sts2-rs/LICENSE) and [notice](https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/NOTICE) for the external dependency.
