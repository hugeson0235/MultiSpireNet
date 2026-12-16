# MultiSpireNet experiment specification

[한국어 상세 명세](docs/specification.ko.md) · [Run instructions](README.md) · [Related work](docs/related-work.md)

**Question.** Under equal training decision budgets, how does Transformer size affect the performance of character specialists and a shared generalist in solo Slay the Spire 2?

**Current build.** Use game v0.115.0 through [Spire Mentor at afe80c5](https://github.com/tfriedel/spire-mentor/tree/afe80c52af115e71fb256d9357bad2a326ea2c2d). The [player input patch](engine/player-input.patch) and [combat progress patch](engine/stalemate.patch) apply to this revision at build time. The Rust adapter selects this build on every worker. The checkpoint includes the revision, core and tokenizer source hashes, observation and action schema, framework versions, optimizer, model and rollout state. Keep the engine and dependency locks fixed throughout a comparison.

**First run.** Large generalist (Mixed), trained from scratch. This run measures how one shared model performs across the six characters. A size or specialization comparison requires the additional policies below. The CLI starts one selected policy per invocation.

## Experiment matrix

The full comparison trains seven independent policies from scratch at each of three sizes. The six specialists play Ironclad, Silent, Defect, Regent, Necrobinder and Fool respectively. The seventh policy plays all six equally. All policies see the character and the current Ascension level.

| Policy | Decisions per model | Decisions per supported character |
|---|---:|---:|
| Each specialist | $N$ | $N$ |
| Generalist | $N$ | $N/6$ |

Use **$N=999{,}997{,}440$ training decisions per policy**, the nearest multiple of a full 24,576-decision rollout to one billion. Each generalist character gets 166,666,240 decisions. The complete 21-policy matrix uses 20,999,946,240 decisions per training seed.

Count each prompt answered by the policy as one decision. A card and its target form one action. A prompt with only one option still uses one decision, one discount step and one value target. Its action probability is one, so its direct policy gradient and entropy are zero. Track the number of these prompts separately. Internal game effects that present no prompt, evaluation games and repeated PPO passes do not consume the budget. Report wall time separately.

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

### Which actions the policy controls

The Rust adapter uses [run prompts](src/prompts.rs) and [combat actions](src/combat.rs) directly. It bypasses Spire Mentor’s learning driver. Each legal action has a distinct token and execution index. The model pads to the longest list in each batch. It has no fixed candidate count, truncation or merging rule. With two identical playable cards, two legal targets per card and End Turn, the policy scores five actions. Separate copies therefore give that play more aggregate probability at equal logits.

| Prompt | Choices |
|---|---|
| Rewards | Take or skip individual items, including gold, in any order. Proceed when the screen allows it. A card-removal reward can be cancelled. |
| Crystal Sphere | Choose a tool and a fogged cell on the 11 × 11 board. The initial 97 fogged cells give 194 actions. The [encoder](src/features.rs) supplies visible tiles, coordinates and remaining uses. It supplies no hidden contents, coverage scores or recommended clicks. |
| Potions | Use eligible potions outside combat and discard by slot wherever the game permits. Combat potion use and discards have separate actions. |
| Card offers | Back out to the rewards screen and reopen the same offer. A used Driftwood reroll stays spent. Skipping the reward on the outer screen discards it. |
| Campfire | Cancel Smith even with a single target. Cancel Cook before picking or after the first pick. The second pick commits the effect. |
| Gnarled Hammer and Kifuda | Enchant zero to three eligible cards. Finish early without using the remaining picks. |
| Events | Include legal lethal options. Trial → Reject → Double Down opens a second decision. Cancel returns to the same page. Confirm ends the run. |
| Nested card effects | Answer each player prompt, including optional skips and successive picks during automatic card plays. |
| Claws | Select zero to six eligible cards individually, then confirm. The player controls both the count and the cards. |

Game rules still resolve effects that require no player input. Examples include gold paid when a treasure chest opens, Neow granting the chosen blessing, forced hand selections, and the game's Vakuu selector. The simulator combines room entry and chest opening in one transition. The player can still skip the relic. Each actual prompt counts even when it has just one legal button.

An [inline choice](engine/src/player_input.rs) pauses the enclosing action before the engine can substitute its first legal card. The adapter retains the state from before that action and the answers given so far. It replays that action on a private copy until the next prompt or completion. Only the completed attempt commits its effects. Replaying an answer consumes no extra decisions, RNG draws or rewards.

The policy controls End Turn throughout combat. Training and evaluation end the episode as a `stalemate` after **10 consecutive completed combat rounds** in which neither the player nor any enemy loses HP. Any HP loss by one of those characters breaks the streak, even if healed in the same round. Block loss, Osty HP changes, extra turns within a round and individual prompts do not count as round boundaries. Each combat starts a new counter. Replay reconstructs it across checkpoints and rollout boundaries.

The action ending the tenth quiet round consumes one decision, gives no additional reward and ends the return stream. The next training episode uses a fresh seed at the same character and difficulty. The evaluation report includes stalemates among unfinished games and excludes them from the win-rate denominator. A stalemate leaves a paired comparison incomplete. No global step limit applies. A cycle outside combat can still keep a greedy evaluation open indefinitely.

Combat card offers keep all candidates. The adapter restores full indices before tokenization. When the policy picks a card beyond slot 255, the engine swaps that card into an unused byte slot for resolution. Previous picks keep their slots. Tests exercise 301 cards plus skip and a 300-card multi-pick. The engine still stores the *number of picks within one effect* in a byte. Available memory and the simulator's fidelity remain practical limits. Training surfaces simulator errors and evaluation records them separately from losses.

### Reward

Each cleared floor receives exactly one reward. Choose the first matching row.

| Cleared floor | Total reward |
|---|---:|
| Run victory | +1.00 |
| Other boss | +0.10 |
| Elite | +0.02 |
| Any other floor, including noncombat rooms | +0.01 |

The engine increments its floor counter on entry. Pay on returning to the map, entering the next room directly or winning. Use the resolved room type. Combat statistics record a defeated elite or boss immediately, while the reward waits for floor completion. This keeps a kill, a reward screen and the closing dialogue on the same floor from earning separate payments. At A10 the two Act 3 bosses occupy distinct floors. The first pays +0.10 and the winning floor pays +1.00.

Sum the payments if one decision clears multiple floors. Floor depth, individual enemies and HP changes have no effect. Death or a stalemate leaves the current floor unpaid. Preserve the counters across checkpoints and reset them for each new game. The experiment manifest and checkpoint store `highest_per_floor` to distinguish this rule from earlier additive runs. Compatible runs that only rewarded floor clears and victories keep their original coefficients and $\gamma=0.9999$ on resume.

## Inductive bias

One learned policy answers every player prompt. The strongest remaining game-specific assumptions are in **what the model sees**. For example, it can compare the minimum number of fights on the way to a rest site without traversing the map itself. It still has to learn when that matters.

| Source | Information or preference introduced |
|---|---|
| [Combat inputs][combat-inputs] | The encoder computes live damage and block previews, damage against a specific target, target HP plus block, the sum of visible enemy attacks and how much exceeds current block. The last quantity is a simple subtraction. Other game effects can change the actual HP loss. |
| [Map inputs][map-inputs] | Each route can carry eight statistics, including minimum and maximum numbers of elites and rest sites. The encoder includes up to 40 reachable map nodes. This limit applies to map observations only. |
| [Event inputs][event-inputs] | Available previews summarize changes in gold, HP, maximum HP and gains or losses of relics, potions and cards. The tokenizer masks extra gains from a rolled relic. The policy receives no ranking of the options. |
| [Compression][deck-inputs] | The noncombat deck groups matching cards with a count. Some card bundles expose just the first card and bundle size. The generic position feature saturates at 63. Separate action indices can therefore have similar or identical features. |
| [Action distribution](python/multispirenet/model.py) | With five equal logits in the two-card example, the two ways to hit one target have a combined probability of 40%, and End Turn has 20%. Greedy evaluation takes the first maximum on a tie. |
| Objective and sampling | A regular, elite or nonfinal boss floor pays 1%, 2% or 10% of the winning floor reward respectively. A longer loss can earn more than a shorter loss. Starting at A0, balancing characters and counting every prompt determine which examples receive training time. |

The [feature filter](src/features.rs) excludes the privileged stream, legacy RL2 summaries, future intent forecasts, tactical killability, simulated end-turn HP loss and three death-related estimates. These exclusions do not remove the current-turn arithmetic above. The effect of any retained feature on win rate is unknown without a controlled comparison.

[combat-inputs]: https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/sts2-rs/crates/sts2-e2e/src/sctx.rs#L692-L706
[map-inputs]: https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/sts2-rs/crates/sts2-e2e/src/tokens.rs#L1678-L1802
[event-inputs]: https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/sts2-rs/crates/sts2-e2e/src/tokens.rs#L1820-L1873
[deck-inputs]: https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/sts2-rs/crates/sts2-e2e/src/tokens.rs#L1592-L1631

## Model and optimization

| Model | Width | Encoder layers | Attention heads | Head width | Feed-forward width |
|---|---:|---:|---:|---:|---:|
| Small | 128 | 2 | 2 | 64 | 512 |
| Medium | 256 | 4 | 4 | 64 | 1,024 |
| Large | 512 | 8 | 8 | 64 | 2,048 |

Small, Medium and Large have 1,242,241, 4,015,745 and 26,097,793 trainable parameters respectively. Each visible entity starts as a 64-dimensional sum of categorical embeddings and weighted numeric features. The encoder applies a signed log transform to the simulator’s continuous feature columns. Board counters, tile offsets and potion slot numbers use their original scale. Project this sum to model width, then apply the shared pre-LayerNorm entity Transformer. Include learned character and Ascension embeddings in the global token. Encode player-visible resources, cards, enemies, powers, items, map and room options. Exclude hidden draw order, future random outcomes, simulator seeds and strategic recommendations.

The [model](python/multispirenet/model.py) uses a 13,038-row embedding table. The encoder applies bidirectional self-attention to the current observation, including its action tokens. Position information comes from explicit features such as hand slots and map coordinates. Each block uses a GELU feed-forward layer with four times the model width. There is no recurrent state.

The actor applies a shared linear score to each action token and adds a learned per-action-kind scalar initialized to zero. The 128 entries in this bias table index action types. A single softmax covers every legal candidate. [Training](python/multispirenet/ppo.py) samples from this distribution, while [evaluation](python/multispirenet/evaluation.py) takes its argmax. The critic reads the global token. Use one GAE stream across combat and strategic decisions. The current study excludes auxiliary losses, distillation, multiplayer, tree search and mixtures of experts.

| PPO-Clip setting | Value |
|---|---:|
| Discount $\gamma$ | 1.0 |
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

Adam uses the PyTorch defaults for the remaining parameters, including betas (0.9, 0.999), epsilon 1e-8 and zero weight decay. Each full rollout yields 96 global minibatches per epoch. At most 288 optimizer steps reuse those 24,576 decisions. If the global approximate KL exceeds 0.012, skip that minibatch and stop optimization for the rollout. The decision budget advances by the number collected.

## Evaluation

Compare the final checkpoints at exactly $N$ decisions. Evaluate complete fresh runs on matched held-out game seeds for each character and Ascension. Choose the highest-logit legal action for all policies. Draw the same panel from the upper half of the 31-bit seed range for every cell. All training games use the lower half. Evaluation is independent of the curriculum.

- **Primary** — A10 full-run win rate. For each character, compare its specialist with the generalist on the same seeds. Average the six paired win-rate differences with equal character weights.
- **Secondary** — Win rate averaged equally over all 66 character–Ascension combinations, plus per-level results, floors completed, decisions per run and throughput.
- **Reporting** — Save paired outcomes and report unfinished games and errors separately. Distinguish uncertainty across evaluation games from variation across independent training seeds.

A missing, failed or unfinished run leaves its paired comparison incomplete. For A10, report the standard error of paired differences across held-out seeds, averaging over the six characters within each seed. Variation across training seeds requires repeating the experiment with independent initializations.

## Build changes

Use a fresh experiment directory for `public-bags-v2/player-actions-v3`. The new input features, action indices and decision counts make older checkpoints incompatible with both evaluation and resume, even on the same game version. Keep old results with their original code and simulator.

For future upgrades, verify all six characters against the pinned simulator. Update the Cargo pins and build selection, check the feature layout and run the full verification suite before training.
