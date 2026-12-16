# MultiSpireNet

Train a Transformer with PPO on solo Slay the Spire 2 runs through [Spire Mentor's Rust simulator](https://github.com/tfriedel/spire-mentor/tree/afe80c52af115e71fb256d9357bad2a326ea2c2d). The adapter pins **game v0.115.0**. The default training command starts **one Large generalist** that plays all six characters. No trained weights are bundled.

| Default experiment | Setting |
|---|---|
| Model | 26,097,793 parameters, width 512, 8 layers, 8 heads |
| Training decisions | 999,997,440 total, 166,666,240 per character |
| Curriculum | A0 to A10, degree-10 Bernstein blend over the entire budget |
| Reward | One payment per cleared floor. Regular +0.01, elite +0.02, boss +0.10, victory +1.00 |
| Discount and GAE | γ = 1.0, λ = 0.99 |
| Rollout | 32 groups × 6 lanes × 128 decisions, 40,690 updates |
| Primary evaluation | Greedy A10 win rate on held-out seeds |

Each player prompt counts as one training decision, including a prompt with only one legal action. The Transformer scores a variable number of actions. Identical cards in different hand slots keep separate entries. Reusing samples in PPO leaves the decision count unchanged.

Each cleared floor earns only its highest applicable [reward](SPECIFICATION.md#reward). The winning floor pays **+1.00 total**. At A10 the two final bosses occupy separate floors. The first pays +0.10 and the winning floor pays +1.00.

The policy decides when to take rewards, reopen offers, cancel selections, reroll or end a turn. After 10 consecutive completed combat rounds without an HP decrease for the player or any enemy, the simulator terminates the episode as a stalemate. Block and damage taken by Osty do not reset the streak. A greedy policy can still loop indefinitely by opening and closing the same offer. The encoder still supplies [derived features](SPECIFICATION.md#inductive-bias), including damage previews and route statistics. The floor bonus and the order of difficulties also shape learning.

[Experiment specification](SPECIFICATION.md) · [한국어 상세 명세](docs/specification.ko.md) · [Compute budget](docs/budget.md) · [Related work](docs/related-work.md)

## Install

Use Python 3.11–3.13, [uv](https://docs.astral.sh/uv/), Git, a C linker and [rustup](https://rustup.rs/). Rustup reads the pinned toolchain from `rust-toolchain.toml`. The first build fetches the simulator from GitHub. The [build script](engine/build.rs) verifies the pinned core, copies it into the build directory and applies the [player input](engine/player-input.patch) and [combat progress](engine/stalemate.patch) patches there. The Cargo checkout stays unchanged. For a vendored build, set `STS2_CORE_SOURCE` to the matching `sts2-core` directory.

```bash
# CPU development and inference
uv sync --locked --extra cpu --extra dev
source .venv/bin/activate
multispirenet info
pytest -q
```

For training on a Linux NVIDIA host with a CUDA 12.8-compatible driver, select the CUDA wheel instead.

```bash
uv sync --locked --extra cuda --extra dev
source .venv/bin/activate
multispirenet info
```

The CPU and CUDA extras are mutually exclusive. Commands below use the activated environment. Use `maturin develop --release --locked` after editing Rust. Run `cargo test --lib --release --locked`, `cargo clippy --release --locked --all-targets -- -D warnings`, `ruff check python tests` and `ruff format --check python tests` for additional checks.

## Try the pipeline on CPU

Use a separate directory for smoke tests. This small run deliberately stops halfway, then resumes with the same schedule. The final evaluation plays one full game in each of the 66 character and difficulty combinations.

```bash
multispirenet train --root runs/v0.115.0/smoke --size small --budget 384 --groups 1 \
  --horizon 32 --minibatch 96 --max-updates 1
multispirenet train --root runs/v0.115.0/smoke --size small --budget 384 --groups 1 \
  --horizon 32 --minibatch 96 --resume
multispirenet eval runs/v0.115.0/smoke/small/generalist/latest.pt --device cpu \
  --games 1 --out runs/v0.115.0/smoke/results.json
```

## Train one Large generalist

First measure throughput at the intended batch sizes. These commands use four visible GPUs on one machine. Each process owns its assigned games. PyTorch DistributedDataParallel synchronizes the policy updates. Each GPU collects eight complete groups per rollout. Global batches, budget and curriculum stay fixed. `--workers` and `--threads` apply **per process**. Adjust them to the host.

```bash
torchrun --standalone --nproc-per-node=4 -m multispirenet bench \
  --device cuda --bf16 --size large --policy generalist \
  --groups 32 --horizon 128 --minibatch 256 --workers 4 --warmup 1 --updates 3
```

The benchmark is disposable. Use its aggregate `decisions_per_second` for time estimates. The following training example saves a checkpoint after two real updates, without changing the full-run interpolation. Remove `--max-updates 2` to start an uninterrupted run.

```bash
multispirenet plan --root runs/v0.115.0/large-0 --seed 0 --bf16
torchrun --standalone --nproc-per-node=4 -m multispirenet train \
  --device cuda --bf16 --size large --policy generalist \
  --root runs/v0.115.0/large-0 --seed 0 --workers 4 --max-updates 2
torchrun --standalone --nproc-per-node=4 -m multispirenet train \
  --device cuda --bf16 --size large --policy generalist \
  --root runs/v0.115.0/large-0 --seed 0 --workers 4 --resume
```

For one GPU, replace the torchrun prefix through `-m multispirenet` with `multispirenet`. Use a fresh directory for each experiment. For multiple processes, the total groups, groups per rollout and global minibatch must all divide evenly among the processes. The optional `--bf16` uses mixed precision in the Transformer. Log probabilities, GAE and losses stay in float32.

To run the [PPO stability experiment](experiments/ppo_stability.md) settings from scratch, use a new root and pass `--lr 1e-6 --minibatch 512 --entropy-coef 0.002` to both `plan` and `train`. Repeat these options when resuming. Omitting the options selects the original defaults of 1e-4, 256 and 0.002.

Floor depth never changes the payout. The manifest and checkpoint record the `highest_per_floor` rule. Earlier additive runs require their original code. When resuming a compatible run that used only floor and win rewards, `--resume` keeps those rewards and its original γ of 0.9999. Use a fresh root for the new settings.

For long observations on a memory-limited GPU, add `--checkpoint-tokens 65536` to `train`. With 512 rows per GPU, this recomputes Transformer activations during backpropagation when the longest padded sequence reaches 128 tokens, including the global token. It trades extra computation on those minibatches for lower peak memory. The setting is optional and can change on resume. Use `--save-every 5` separately to save the training state every five updates.

### What gets saved

- `experiment.json` and `levels.npy` record one configuration and schedule for the whole comparison. The training seed and budget determine the schedule before the first decision.
- `large/generalist/metrics.jsonl` records cumulative decisions and Ascension counts. Each update also logs `rollout_decisions`, `single_option_decisions`, optimizer samples, completed floors, defeated elites and bosses, wins, `stalemates` and timing. The actual reward paid in that rollout is `reward_cents / 100`. Stalemates count as terminal episodes and give no extra reward. The log reports the mean KL of accepted minibatches in `approx_kl` and the rejected minibatch’s KL in `kl_at_stop` when early stopping fires. Divide the sum of single-option counts by the sum of rollout counts for the fraction of prompts with one legal action. Throughput includes rollouts and optimization. Checkpoint I/O and evaluation add wall time.
- `large/generalist/latest.pt` is written atomically after the first update, every 50 updates by default and at a requested stop. It contains model and optimizer weights, reward coefficients, the schedule and position, and each process's random state and unfinished games. Replaying seeds and action histories must reproduce each observation digest, step count and saved floor, elite and boss counts.

Resume with the same reward coefficients, build, options, process count, device type, PyTorch thread count and package versions. Start a fresh run directory for the `public-bags-v2/player-actions-v3` schema. Checkpoints with an earlier engine or schema require their original code for evaluation or resume. CUDA kernels may vary numerically. Evaluation can load a CUDA checkpoint on CPU.

## Track training

Run the [dashboard](tools/dashboard.py) in a separate terminal on the training machine. Pass the policy directory containing `metrics.jsonl`. Python’s standard library is sufficient. The dashboard reads the log, checks the checkpoint timestamp and samples GPU 0 with `nvidia-smi` when available.

```bash
python tools/dashboard.py runs/v0.115.0/large-0/large/generalist --port 6006
```

Open [the live dashboard](http://127.0.0.1:6006/) on that machine. For a remote job, run the following command on your own computer with your usual SSH destination, then open the same link. Leave the SSH connection open while viewing.

```bash
ssh -N -L 127.0.0.1:6006:127.0.0.1:6006 user@training-host
```

The dashboard listens on loopback and refreshes every 10 seconds. It also writes a self-contained `progress.html` in the policy directory. Reopen the file for a newer snapshot. Add `--once` to generate a single snapshot without starting a server.

The chart shows individual updates and a trailing 10-update mean. For mean floor, divide the sum of `episode_floors` by the sum of `episodes` across the window. This counts every floor cleared in a game that ended in the window, including floors cleared during earlier updates. Game length uses `episode_decisions` the same way. Both include combat stalemates. Win rate uses wins and losses only. Older logs without complete episode statistics show a dash for those metrics. The ETA uses up to 100 recent update intervals and includes checkpoint time. All performance numbers here come from training games. Use held-out evaluation for comparisons between policies.

## Evaluate and compare

```bash
multispirenet eval runs/v0.115.0/large-0/large/generalist/latest.pt --device cpu \
  --games 100 --seed 42 --out runs/v0.115.0/large-0/generalist.json
```

Here `--games 100` means **100 held-out seeds per cell**, or 6,600 games for a generalist. A specialist plays only its 11 cells. Reports preserve every seed, outcome, decision count and completed floor count. Evaluation applies the same 10-round combat rule as training. The report includes stalemates in `unfinished` and also shows their count separately. Win rates use wins and losses only. There is no general step limit, so a cycle outside combat can keep a game open indefinitely.

To compare with specialists, train and evaluate `ironclad`, `silent`, `defect`, `regent`, `necrobinder` and `fool` with the same root, size and settings. Change only `--policy` and the evaluation output name. Combine the seven evaluation reports for one model size and training seed.

```bash
multispirenet compare runs/v0.115.0/large-0/{ironclad,silent,defect,regent,necrobinder,fool,generalist}.json \
  --out runs/v0.115.0/large-0/paired.json
```

Positive differences favor the specialist. The command checks final budgets and pairs by character, Ascension and held-out seed. Missing outcomes leave the affected comparison incomplete. Repeat for `small` and `medium` if running the full matrix.

## Simulator and scope

The Rust adapter gets player prompts from Spire Mentor’s solo `RunManager`. The shared actor and critic see the public observation and each legal action. The policy handles loot, potion management, rerolls, optional card transformations and Crystal Sphere clicks. See [which actions the policy controls](SPECIFICATION.md#which-actions-the-policy-controls) for details and engine limitations. No privileged tokens, future-intent forecasts, teacher logits, search or auxiliary losses are used. Simulation fidelity depends on the pinned upstream build. A new game version requires a verified engine upgrade and a fresh experiment.

Slay the Spire 2 belongs to Mega Crit. This research project is unaffiliated with Mega Crit. See Spire Mentor's [license](https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/sts2-rs/LICENSE) and [notice](https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/NOTICE) for the external dependency.
