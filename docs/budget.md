# Decision and compute budgets

The first run is **one Large generalist**. It gets 999,997,440 decisions across the six characters, regardless of the number of devices. The full size-by-specialization comparison uses 21 times that budget for each independent training seed.

## How long will it take?

Measure a few full updates using the same devices, worker counts, precision and batch sizes as the training run. Use the aggregate fresh decisions per second including PPO optimization. Include single-option prompts. Exclude internal effects without a prompt, PPO reuse and evaluation. For one shared model, wall hours equal the decision budget divided by the aggregate rate and by 3,600. Multiply by the device count to get allocated GPU-hours.

| Aggregate decisions/s | One Large generalist | GPU-hours with four GPUs allocated |
|---:|---:|---:|
| 1,000 | 11.57 days | 1,111 |
| 2,000 | 5.79 days | 556 |
| 2,500 | 4.63 days | 444 |
| 3,000 | 3.86 days | 370 |
| 4,000 | 2.89 days | 278 |

These are arithmetic scenarios. No RTX 6000 Ada throughput has been measured for this project. To finish in four days, the four GPUs together need at least 2,894 decisions/s on average, including time lost to checkpoints and interruptions. Benchmark again as the policy starts reaching longer, more complex runs.

```bash
# One shared model, measured aggregate rate
multispirenet estimate --single --devices 4 --rates 2500

# Full comparison, hypothetical concurrent single-device rates for Small, Medium, Large
multispirenet estimate --devices 4 --rates 4000 2000 1000
```

The second command schedules 21 separate jobs, longest first, on the least busy device. Its example rates give 37.6 days and about 3,403 busy GPU-hours. Different batch sizes, CPU contention or gradient synchronization costs can materially change either estimate.

## Reference experiments

[AlphaDefect's public logs](https://github.com/hmty-CHEN/AlphaDefect-Public/tree/51b6ccba61d181740a040be0d76874a8f72ad544/data/training) give a useful reference for the proposed budget. Sort each learner CSV by `time` and take the elapsed time between the first logged update and the first row whose `total_steps` reaches one billion. This includes pauses and rollbacks.

| Line | First 1B elapsed hours | Last logged training decisions | Log span |
|---|---:|---:|---:|
| Regent | 30.4 | 2.202B | 69.5 h |
| Silent | 40.2 | 1.327B | 65.4 h |
| Defect (machine B log) | 47.5 | 6.187B | 235.7 h |

The [infrastructure report](https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/03_system_and_infrastructure.md#L49-L71) describes rented RTX 3090 and 4090 machines, changes in throughput, and a later 6.7B Defect total. These are different models and simulator configurations.

[SpireNet v2.0 checkpoints on v0.114.0](https://github.com/YuuLuo/spirenet/blob/v2.2/docs/TRAINING.md#L152-L175) report 21.39B samples for the Ironclad 4M line and 9.83B, 10.36B and 0.70B on the Silent, Fool and Defect 19M lines. Some histories include earlier game builds or teacher initialization. Its [README](https://github.com/YuuLuo/spirenet/blob/v2.2/README.md#L244-L247) and [training guide](https://github.com/YuuLuo/spirenet/blob/v2.2/docs/TRAINING.md#L34-L40) report about 55–70k samples/s for 4M and 25–32k for 19M on four RTX 5090s. Applying those rates to the four counters gives roughly 1,065–1,361 GPU-hours. This estimate does not establish actual billed time or account for all prior teacher, search and evaluation work.
