# Large generalist PPO stability experiment

The trial started at update 1,075, after 26,419,200 training decisions. The checkpoint had already switched to the 10-round combat stalemate rule. All trials used the same model weights, Adam state, seed 0, curriculum, saved games and random states. They ran on one GRID A100D-20C in BF16 with 8 simulator workers and 2 PyTorch CPU threads. The main run kept its original PPO settings and decision budget.

The checkpoint, raw logs and interactive results are local experiment artifacts. The tables below summarize all 72 consecutive updates and the paired measurements.

## Findings

- For the most consistent policy changes, the strongest tested setting was **learning rate 3e-7, minibatch 512, entropy coefficient 0.005**. All 12 rollout averages stayed below 0.012 and the median number of accepted samples rose from 256 to 4,096. Decision throughput fell by 15.3%. The largest 1% of state-level KL values accounted for about 99.7% of the KL on average, so a low mean still permits large changes on individual states.
- For higher throughput with some overshoot, **1e-6, 512, 0.002** achieved 5,743 decisions/s and stayed below the target on 10 of 12 updates. Raising the entropy coefficient to 0.005 at that rate had little effect on the overshoot count or mean KL. The original proposal of 3e-5, 512, 0.005 exceeded the target on all 12 updates.
- **Every configuration still triggered minibatch early stopping on all 12 updates.** No run finished one full pass through a rollout. The lower rates allowed more optimization before the stop.
- Reopening and cancelling card rewards accounted for 52–56% of decisions in these trials. After excluding those decisions, the original proposal processed about 2,934 decisions/s compared with 3,049 for the live configuration. The 10-round rule applies only during combat.
- These results describe a short continuation of one checkpoint at one training seed. None of the trials produced a victory. They establish differences in short-term stability and cost. Longer runs across seeds would be needed to draw conclusions about playing strength.

## How to read the results

Each update collected 24,576 decisions across 192 simultaneous games. PPO used its original clip of 0.2, a target KL of 0.012 and up to three epochs. The training loop checks approximate KL **before** a minibatch update. When the second minibatch exceeds the threshold, the first optimizer step has already changed the policy. The ordinary `approx_kl` log can then show zero. The new `kl_at_stop` metric reports the rejected minibatch.

The tables use the mean categorical KL from the rollout policy to the updated policy, computed over all legal actions at each probed state. This measures the change left by the entire update. A rollout mean can stay below 0.012 even when one minibatch triggers early stopping. Forced moves are included with zero KL.

## Twelve consecutive updates

Each configuration started independently from the same checkpoint and then generated its own rollouts. Each trial measured every state across 294,912 decisions. Throughput includes rollouts and optimization. It excludes diagnostic passes, startup and checkpoint I/O. The sample column gives the median number of accepted optimizer samples per update.

| Learning rate | Minibatch | Entropy coefficient | Mean KL | Peak KL | Above 0.012 | Median samples | Decisions/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1e-4` | 256 | 0.002 | 0.19522 | 0.44374 | 12/12 | 256 | 6,406 |
| `3e-5` | 512 | 0.005 | 0.05848 | 0.11716 | 12/12 | 512 | 6,709 |
| `1e-6` | 512 | 0.005 | 0.00724 | 0.02406 | 2/12 | 2,560 | 5,671 |
| `3e-6` | 512 | 0.002 | 0.01307 | 0.02727 | 6/12 | 1,792 | 5,866 |
| `1e-6` | 512 | 0.002 | 0.00705 | 0.02302 | 2/12 | 2,816 | 5,743 |
| `3e-7` | 512 | 0.005 | 0.00250 | 0.00376 | 0/12 | 4,096 | 5,424 |

| Learning rate | Minibatch | Entropy coefficient | One-step updates | Repeated reward choices | Floors per 1,000 decisions | Samples optimized/s |
|---|---:|---:|---:|---:|---:|---:|
| `1e-4` | 256 | 0.002 | 12/12 | 52.41% | 34.45 | 67 |
| `3e-5` | 512 | 0.005 | 10/12 | 56.27% | 31.72 | 163 |
| `1e-6` | 512 | 0.005 | 0/12 | 54.15% | 33.08 | 679 |
| `3e-6` | 512 | 0.002 | 2/12 | 52.41% | 34.29 | 468 |
| `1e-6` | 512 | 0.002 | 0/12 | 54.41% | 32.55 | 728 |
| `3e-7` | 512 | 0.005 | 0/12 | 54.52% | 32.32 | 1,158 |

## Five paired rollouts

| Learning rate | Minibatch | Entropy coefficient | Mean KL | Above 0.012 | Median samples |
|---|---:|---:|---:|---:|---:|
| `1e-4` | 256 | 0.002 | 0.11675 | 5/5 | 256 |
| `3e-5` | 256 | 0.002 | 0.04275 | 5/5 | 256 |
| `3e-5` | 512 | 0.002 | 0.05156 | 5/5 | 1,024 |
| `3e-5` | 512 | 0.005 | 0.05260 | 5/5 | 1,024 |
| `1e-5` | 512 | 0.005 | 0.02603 | 5/5 | 1,536 |
| `3e-6` | 256 | 0.005 | 0.01651 | 3/5 | 1,536 |
| `3e-6` | 512 | 0.002 | 0.00941 | 1/5 | 2,048 |
| `3e-6` | 512 | 0.005 | 0.01075 | 2/5 | 2,048 |
| `1e-6` | 256 | 0.002 | 0.01003 | 2/5 | 2,048 |
| `1e-6` | 512 | 0.002 | 0.00760 | 1/5 | 3,072 |
| `1e-6` | 512 | 0.005 | 0.00638 | 1/5 | 2,560 |

For the paired comparison, each update used one shared rollout and identical initial weights, Adam state and minibatch shuffle for each configuration. Only the baseline supplied the following rollout. The KL probes used the same 3,072 randomly sampled states for every alternative on a given rollout. The five paired control updates and all 12 consecutive baseline updates matched the corresponding live training statistics, excluding timing. Repeating the 12-update baseline and original proposal with the reward diagnostics reproduced every optimizer statistic, floor and episode count and full-rollout KL value.

A repeated reward decision is an open or cancel action on the identical encoded screen from two steps earlier, alternating between opening and cancelling a card offer. The measurement ignores the first two actions in each sequence and repetitions across rollout boundaries. It is a lower bound for this pattern. The experiment did not impose any new reward-screen limit.

## Reproduction

To run the same protocol, set `checkpoint` below to a compatible training checkpoint. Reproducing the exact numbers requires the archived local checkpoint after migration to the stalemate rule (SHA-256 `ebec70c8137d299616517fdf1c160535923ab9c6938263612aea4ba52acf6eea`). The migration restarted four games.

Run the [experiment script](ppo_stability.py) from the repository root with the project virtual environment active. It opens new output files exclusively and cannot overwrite an existing checkpoint.

```bash
checkpoint=runs/stall/u1075/large/generalist/latest.pt
out=$(mktemp -d)
python experiments/ppo_stability.py "$checkpoint" "$out/paired.jsonl" --updates 5
for arm in baseline proposed 1e-6 3e-6_base_entropy 1e-6_base_entropy 3e-7; do
    python experiments/ppo_stability.py "$checkpoint" "$out/$arm.jsonl" --mode "$arm" --updates 12 --full
done
```

These measurements used the local CPU-optimized build with mimalloc. The Python package and simulator must match the checkpoint. The simulator core fingerprint was `5fcbb9a84efad30f`. Timing depends on the host and the games encountered.
