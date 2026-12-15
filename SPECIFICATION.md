# STS2Net experiment specification

**Question.** Under equal training decision budgets, how does Transformer size affect the performance of character specialists and a shared generalist in solo Slay the Spire 2?

**Current build.** Use game v0.115.0 through [Spire Mentor at afe80c5](https://github.com/tfriedel/spire-mentor/tree/afe80c52af115e71fb256d9357bad2a326ea2c2d). The Rust adapter selects this build on every worker. The checkpoint includes the revision, core and tokenizer source hashes, observation and action schema, framework versions, optimizer, model and rollout state. Keep the engine and dependency locks fixed throughout a comparison.

**First run.** Large generalist (Mixed), trained from scratch. This run measures how one shared model performs across the six characters. A size or specialization comparison requires the additional policies below. The CLI starts one selected policy per invocation.

## Experiment matrix

The full comparison trains seven independent policies from scratch at each of three sizes. The six specialists play Ironclad, Silent, Defect, Regent, Necrobinder and Fool respectively. The seventh policy plays all six equally. All policies see the character and the current Ascension level.

| Policy | Decisions per model | Decisions per supported character |
|---|---:|---:|
| Each specialist | $N$ | $N$ |
| Generalist | $N$ | $N/6$ |

Use **$N=999{,}997{,}440$ training decisions per policy**, the nearest multiple of a full 24,576-decision rollout to one billion. Each generalist character gets 166,666,240 decisions. The complete 21-policy matrix uses 20,999,946,240 decisions per training seed.

Count one choice among multiple legal actions as one decision. Exclude forced transitions, evaluation, and repeated PPO optimization passes. Apply rewards from forced transitions to the preceding decision. Report wall time separately from decision counts.

## Bernstein curriculum

The only curriculum is a degree-10 Bernstein blend over A0 through A10. For normalized decision progress $p$ from 0 to 1, the training weight for Ascension $k$ is

$$
w_k(p)=\binom{10}{k}p^k(1-p)^{10-k},\qquad k=0,\ldots,10.
$$

Draw $k$ from $\mathrm{Binomial}(10,p)$. The endpoints are deterministic. The weights sum to one, the expected level is $10p$, and the variance is $10p(1-p)$. The distribution broadens in the middle and narrows toward A10.

| Decision progress | Mean level | Most likely level | Probability of that level |
|---:|---:|---:|---:|
| 0% | 0 | A0 | 100.00% |
| 10% | 1 | A1 | 38.74% |
| 25% | 2.5 | A2 | 28.16% |
| 50% | 5 | A5 | 24.61% |
| 75% | 7.5 | A8 | 28.16% |
| 90% | 9 | A9 | 38.74% |
| 100% | 10 | A10 | 100.00% |

Use the full budget for the blend. It replaces the discrete stages, the 80/20 replay rule and the final A10 block. There is no performance threshold. For linear progress,

$$
\int_0^1 w_k(p)\,dp=\frac{1}{11}.
$$

Every level therefore has about **9.09% expected exposure** across a long training run. A10 remains the primary evaluation level. A finite schedule will fluctuate, so save and report the actual decision counts by level.

### Matching exposure across policies

Sample the curriculum in fixed units of decisions. Sampling only when a game ends would give difficulties with longer games more decisions per draw.

1. Choose one rollout length $H$ and a common budget $N$ for the entire comparison. Use $G=N/(6H)$ complete groups, with $G\ge2$. Each group contains six chunks of $H$ decisions.
2. Before training, generate one schedule per training seed with a separate curriculum random stream. For group $g=0,\ldots,G-1$, use $p_g=g/(G-1)$ and sample one level $k_g$. Save the schedule and reuse it across all 21 policies. Each policy collects its own trajectories.
3. At level $k_g$, each specialist collects six chunks with its character. The generalist collects one chunk per character. This gives every policy exactly the same number of decisions at every sampled level and gives the generalist equal character exposure within each level.
4. Keep each environment's character and difficulty fixed for the whole run. Pause and resume unfinished games by character and level. When a run ends within a chunk, begin a fresh run at the same setting to fill the remaining quota. Bootstrap at a chunk boundary and terminate the return at a true episode end. Never carry rewards across resets.
5. Combine complete groups into PPO batches collected with a frozen behavior policy. Save the schedule position, unfinished runs, reward ledgers, random states, model and optimizer for exact resume.

Fix $H=128$ and collect 32 groups per update. The resulting 1,302,080 groups take 40,690 PPO updates. A pause after a limited number of updates leaves the original progress axis intact. A different budget generates a separate experiment and schedule. Use short-budget trials only for validation.

The default implementation runs in a single process. With torchrun, replicas split complete groups and synchronize gradients. The group count, minibatch size and decision budget are global. All workers use the same policy weights, disjoint game seeds, global advantage statistics and a common KL stopping decision.

## Environment and reward

Use a synchronous Rust batch through PyO3 with PyTorch inference. Worker count, concurrent environments and device are runtime settings. Logical chunks need not run simultaneously. Check deterministic replay, legal actions, observation visibility, floor credit and checkpoint recovery before benchmarking throughput.

$$
r_t=0.01\,\Delta F_t+0.10\,\Delta B_t+\mathbf{1}\{\text{run won on this transition}\}.
$$

Count each newly completed floor ($\Delta F_t$) once, including noncombat rooms. The upstream floor counter increments on entry. Pay when returning to the map, moving past a room during forced actions, or winning. Death in the current room earns no floor credit for that room.

Count each defeated boss encounter ($\Delta B_t$) once, as soon as the fight is won. Both Act 3 fights at A10 count separately. Entering a boss room, losing the fight or collecting loot earns no boss bonus. Credit victory once per run. The final boss, floor and victory together pay +1.11.

Preserve floor and boss counts across pauses and restores. Keep the coefficients constant. HP, individual enemy kills, elites and death earn no additional reward.

## Model and optimization

| Model | Width | Encoder layers | Attention heads | Head width | Feed-forward width |
|---|---:|---:|---:|---:|---:|
| Small | 128 | 2 | 2 | 64 | 512 |
| Medium | 256 | 4 | 4 | 64 | 1,024 |
| Large | 512 | 8 | 8 | 64 | 2,048 |

Small, Medium and Large have 1,239,745, 4,013,249 and 26,095,297 trainable parameters respectively. Each visible entity starts as a 64-dimensional sum of categorical embeddings and weighted numeric features. Numeric values use a signed log transform. Project this sum to model width, then apply the shared pre-LayerNorm entity Transformer. Include learned character and Ascension embeddings in the global token. Encode player-visible resources, cards, enemies, powers, items, map and room options. Exclude hidden draw order, future random outcomes, simulator seeds and strategic recommendations.

Use a single softmax over complete legal actions and one scalar return critic. Train with one GAE stream across combat and strategic decisions. The current study excludes auxiliary losses, distillation, multiplayer, tree search and mixtures of experts.

| PPO-Clip setting | Value |
|---|---:|
| Discount $\gamma$ | 0.9999 |
| GAE $\lambda$ | 0.99 |
| Clip | 0.20 |
| Adam learning rate | 0.0001 |
| Epochs per rollout | Up to 3, with KL early stopping |
| Global minibatch | 256 |
| Value loss coefficient | 0.5 |
| Entropy coefficient | 0.002 |
| Maximum gradient norm | 1.0 |
| Target approximate KL | 0.012 |
| Advantage normalization | Enabled |

## Evaluation

Compare the final checkpoints at exactly $N$ decisions. Evaluate complete fresh runs on matched held-out game seeds for each character and Ascension. Choose the highest-logit legal class for all policies. Draw the same panel from the upper half of the 31-bit seed range for every cell. All training games use the lower half. Evaluation is independent of the curriculum.

- **Primary** — A10 full-run win rate. For each character, compare its specialist with the generalist on the same seeds. Average the six paired win-rate differences with equal character weights.
- **Secondary** — Win rate averaged equally over all 66 character–Ascension combinations, plus per-level results, floors completed, decisions per run and throughput.
- **Reporting** — Save paired outcomes and report unfinished games and errors separately. Distinguish uncertainty across evaluation games from variation across independent training seeds.

A missing, failed or capped run leaves its paired comparison incomplete. For A10, report the standard error of paired differences across held-out seeds, averaging over the six characters within each seed. Variation across training seeds requires repeating the experiment with independent initializations.

## Build changes

Use a separate experiment directory for v0.115.0. Spire Mentor keeps the v0.114.0 vocabulary and feature layout and selects the v0.115.0 card types and hit counts. The adapter therefore retains its observation and action schema. Keep v0.114.0 checkpoints and results with their original engine. Never resume or compare runs across builds.

For future upgrades, verify that the simulator and end-to-end driver support all six characters. Update the Cargo pins and build selection, check the feature layout and run the full verification suite before training.
