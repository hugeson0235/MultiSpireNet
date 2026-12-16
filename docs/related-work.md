# Reinforcement learning for Slay the Spire 2

## The research question

**Can one policy trained from scratch on six characters match a specialist when each policy gets the same number of decisions?** [Anthony’s Bane][bane] already plays all six on v0.115.0 after distillation, PPO and search-guided training. [SpireNet][net] releases six specialists. None of the studies reviewed here compares both approaches while holding the simulator build, model size, initialization procedure, curriculum and per-policy budget fixed.

The [MultiSpireNet specification](../SPECIFICATION.md) makes that comparison possible. The first Large generalist can establish how well one 26.1M-parameter model plays all six characters. Measuring the effect of specialization also requires the matched specialists.

## Closest full-run results

These are author-reported solo Ascension 10 (A10) results with **greedy decisions and no search during evaluation**. Each row describes a different evaluation. The percentages cannot isolate the effect of sharing a policy.

| Project | Game build and policy | Reported result | What the result measures |
|---|---|---|---|
| [Anthony’s Bane v4.1][bane] | v0.115.0, one 139.8M-parameter model for six characters | **89.38%** across 24,576 games | C++ simulator, 4,096 games per character. The authors evaluated candidate checkpoints on this panel. |
| [Spire Mentor Instinct][mentor] | v0.115.0, a 6.1M Fool specialist | **52.3%** versus **49.6%** for the previous checkpoint, 1,000 paired seeds | Same Rust simulator family as MultiSpireNet. The new checkpoint received 330M additional decisions. The authors report no significant difference. |
| [SpireNet v2.2][net] | v0.114.0, six separate 20.35M–27.86M models | **91.83%** across 6,000 games | Local re-evaluation, 1,000 games per character. The release provides separate development and blind figures where available. |
| [SpireZero, Wang et al.][zero-release] | v0.113.1, five released 21.9M models | **74.85%** mean calculated from the released fractions | Original five characters. The authors report 4.43B–7.98B decisions per model and 2,000 held-out seeds per character, with 1,999 counted for Ironclad. |
| [AlphaDefect, Chen et al.][alpha] | v0.111.0 and v0.113.1, six specialists | **62.2–76.7%** across individual characters | Each policy handles the whole run. The game build, initialization and test panel vary by character. The paper reports separate search results. |
| [STS2 AI, Chen & Xie][restart-release] | v0.107.1, five 6.6M entity Transformers | **8.05%** mean at A10 and **80.2%** at A0 | Compiled game in a headless host, 2,560 held-out A10 games per character. A0 performance alone gives little guidance about A10. |

### One shared model versus six specialists

The Fool has the lowest win rate in both releases. That makes its individual result worth tracking alongside the average. The two projects use different seeds, game builds, simulators, models and training histories, so subtracting their scores would give a misleading estimate of the effect of specialization.

| Character | [Anthony’s Bane v4.1][bane] shared, v0.115.0 | [SpireNet v2.2][net] specialist, v0.114.0 |
|---|---:|---:|
| Ironclad | 89.04% | 91.90% |
| Silent | 91.43% | 94.30% |
| Defect | 92.58% | 95.60% |
| Regent | 92.85% | 93.40% |
| Necrobinder | 89.21% | 92.10% |
| Fool | 81.15% | 83.70% |

The per-character counts for the selected checkpoint in [Anthony’s Bane’s release records][bane-records] total 21,965 wins in 24,576 games. Its [training scripts][bane-train] start with multiple teachers, include self-generated search targets and finish with targeted event practice and weight averaging. SpireNet reports 5,510 wins in 6,000 games in its [v2.2 release][net]. Its [repository results table][net-readme] describes the older v2.1 weights.

### Other ways to share experience

- [PrentendYan’s agent][shared-ppo] trained one PPO policy from scratch on six characters in v0.113.0. [Later training][mix] changed the character ratio from 5:1:1:1:1:1 in favor of Ironclad to equal shares. The other five characters’ mean A0 win rate rose from 17.3% to 22.2% across checkpoint groups. Ironclad’s A10 mean stayed below 1%. Additional training and the change of mixture occurred together, so the contribution of equal sampling is unresolved.
- [Spire Mentor’s allchar][mentor] shares one network across the original five characters, trained for 11B decisions on v0.111.0. The Fool has a separate network.
- [Wang et al.][zero-paper] trained Ironclad alone and branched the other policies from a shared five-character network. Their paper reports a 73% original-five mean at A10. The table above uses the separate weights release.
- [Spire Zero by shinnku-nikaidou][shared-value] shares two value networks across six characters on v0.114.0 and searches online for actions. It is a separate project from Wang et al.’s SpireZero.

## What the experiments tell us

### What counts as a decision

The [SpireZero release metadata][zero-meta] records the training step counter for each published policy. Every count equals the last update number times 131,072 fresh steps. Each file averages the last three or four evaluation checkpoints from one training run. The [paper][zero-paper] reports different counts in Extended Data Table 1. For the released win rates, use the counts attached to the files.

| Character | Last PPO update | Training decisions | Greedy A10 wins on v0.113.1 |
|---|---:|---:|---:|
| Ironclad | 60,900 | 7,982,284,800 | 1,535 / 1,999 |
| Silent | 56,750 | 7,438,336,000 | 1,490 / 2,000 |
| Defect | 33,800 | 4,430,233,600 | 1,507 / 2,000 |
| Regent | 33,850 | 4,436,787,200 | 1,492 / 2,000 |
| Necrobinder | 51,800 | 6,789,529,600 | 1,460 / 2,000 |

The authors started at A0, distilled the policy once into a fresh network and continued at A10. Four specialists inherited a shared five-character model. Adding the release counters cannot establish how many independent decisions the team collected across all stages.

Each of the five [released configurations][zero-release] sets the final training stage to A10, uses a single PPO pass and disables forced card picks. The paper describes a separate experiment that forced the agent to take certain cards. Each released encoder accepts up to 256 candidates and 192 observation tokens. The [encoder][zero-encoder] keeps the first candidates if the list exceeds that limit.

Suppose the hand contains two identical playable copies of a single-target card, there are two targets and the only other action is ending the turn. SpireZero [enumerates each hand position and target][zero-actions], giving five options. MultiSpireNet [also scores five options](../SPECIFICATION.md#which-actions-the-policy-controls). Selecting one costs one decision.

SpireZero's public [actor][zero-actor] and [training loop][zero-collector] can record a one-option prompt. MultiSpireNet counts each such prompt and logs the total separately. Both expose [individual loot choices and Crystal Sphere clicks][zero-protocol]. MultiSpireNet uses the visible board without handcrafted coverage features. The release does not break down the frequency of each decision type, so there is no reliable conversion factor between the two budgets.

### Rewards and game versions

Wang et al.’s [SpireZero manuscript][zero-paper] is the closest reward study. Extended Data Table 1 gives +0.01 per floor, +0.20 per act boss and +1 for winning. MultiSpireNet pays the highest applicable reward once per cleared floor. A regular floor pays +0.01, an elite +0.02, a boss +0.10 and a victory +1.00. [SpireNet’s training guide][net-train] describes +0.01, +0.10 and +1, alongside elite, death and HP terms, with some training runs reducing shaping over time.

In SpireZero’s Extended Data Fig. 2c, the authors branched from a trained agent and removed the progression bonuses. Win-only training finished 0.7 percentage points below the control after another 860M steps and averaged 0.5 points above it across four readings. That experiment leaves two questions open. Can win-only learning get started from random weights? How much does the boss bonus alone help?

The same [study, Fig. 3][zero-paper], reports that The Fool fell from 55% to 21% after v0.114 changed its cards. Another 300M decisions recovered 10 of those 34 points. This is a concrete reason to evaluate every MultiSpireNet policy on v0.115.0 and report each character separately.

### Training choices and evaluation-time search

- **Training distribution.** [Chen & Xie][restart] compare fresh starts, uniform restarts and failure-driven restarts on Regent and Silent at A0. Each controlled run gets 763 × 65,536 training rows. Their curriculum changes which states the agent revisits. MultiSpireNet’s Bernstein schedule changes difficulty over the decision budget. The five released A10 policies come from separate training histories.
- **Credit assignment.** [AlphaDefect][alpha-train] uses separate advantage calculations for combat and strategic choices. [SpireZero][zero-paper] also lets credit decay more slowly across fights for deck-building decisions. MultiSpireNet uses one advantage calculation for all actions. These papers help interpret a policy that learns combat faster than drafting.
- **Information available to the agent.** [AlphaDefect’s Ironclad ablation][alpha-ablate] covers 1,000 matched seeds at 742M decisions. The raw control won 573 games, the branch without engine-computed consequences won 490, and the branch without combat practice won 581. All branched at 600M decisions. This measures adaptation after a change to an existing policy, so it cannot establish what each configuration would learn from scratch.
- **Search at evaluation.** AlphaDefect reports matched Ironclad seeds for [greedy play][alpha-greedy] and [boss/elite search][alpha-search]. Search won 143 games that greedy play lost and lost 91 games that greedy play won. The net gain was 52 wins in 1,000 games, or **5.2 percentage points**. [SpireNetFool][beam] reports a similar paired test for The Fool, from 843 to 877 wins on 1,000 blind seeds using turn-level beam search. Both comparisons show why greedy play deserves its own result column.

### Related tasks

| Work | Relevance and limits |
|---|---|
| [Kizior, Learning to Draft in Slay the Spire 2][draft] | Only the drafter changes. The remaining agent and combat search stay fixed. On 2,000 paired Ironclad A10 seeds, imitation matched the original drafter and no RL variant showed a clear gain. |
| [Li, Training a Superhuman Slay the Spire AI][apoth] | In the original game, Apotheosis reports 93.53% greedy over 10M games and 97.1% with search over 2,048 games for Ironclad A20 Heart. It separates combat and strategic value estimation. |
| [AlphaStS][alphasts] and [SpireRL][spirerl] | AlphaStS applies AlphaZero to a specified fight. SpireRL evaluates full STS1 runs and reports better intermediate progress alongside zero Act III clears in 42,000 final-policy games. Floors and wins measure different outcomes. |
| [BalatroNet][balatro] and [Jackdaw][jackdaw] | Direct engineering precedents for vectorized Rust simulation, cumulative first-clear rewards and a Bernstein schedule. BalatroNet assigns equal decisions to 15 decks and blends eight stakes. MultiSpireNet allocates equal decisions to six characters and blends eleven levels. |

## How to read the first MultiSpireNet run

The [curriculum generator][schedule] allocates the following decisions with training seed 0. These counts come from generating the schedule before training.

| Decisions | Large generalist | One Large specialist |
|---|---:|---:|
| Total per policy | 999,997,440 | 999,997,440 |
| For a particular supported character | 166,666,240 | 999,997,440 |
| A10 across the whole policy | 90,886,656 | 90,886,656 |
| A10 for that character | **15,147,776** | **90,886,656** |

The design asks how much other characters’ experience can compensate for sixfold less direct practice. Training all six specialists costs six times as many decisions as training one generalist. Report the first generalist’s six greedy A10 win rates and their unweighted mean. Once specialists exist, use the [paired evaluator][evaluator] on the same seeds and report specialist minus generalist for each character. Its standard error measures uncertainty across evaluation seeds. Training variability requires independent training runs.

**Source coverage.** This targeted search used public repositories, author releases, evaluation records and manuscripts hosted on GitHub. Direct access to arXiv and academic search indexes was unavailable. The paper links for [AlphaDefect](https://arxiv.org/abs/2611.31076), [failure-driven restarts](https://arxiv.org/abs/2611.12088) and [SpireZero](https://arxiv.org/abs/2611.37737) come from their authors. These comparisons use published data and the locally generated schedule. See also the [compute budget notes](budget.md).

[bane]: https://github.com/waaadreamer/anthony-bane/releases/tag/v4.1-v115-soup-135m-a10
[bane-records]: https://github.com/waaadreamer/anthony-bane/releases/download/v4.1-v115-soup-135m-a10/unbiased_selection_6char.json
[bane-train]: https://github.com/waaadreamer/anthony-bane/blob/fd9fbf8a16d61f1acfd21bd57d6152ddc703a8af/README.md#L140-L141
[mentor]: https://github.com/tfriedel/spire-mentor/blob/afe80c52af115e71fb256d9357bad2a326ea2c2d/weights/README.md#L1-L65
[shared-ppo]: https://github.com/PrentendYan/sts2-ai/blob/ef787f85f6e012fd602463e014a85f7742572fb8/README.md#L3-L59
[mix]: https://github.com/PrentendYan/sts2-ai/blob/ef787f85f6e012fd602463e014a85f7742572fb8/docs/02_timeline_and_results.md#L164-L180
[net]: https://github.com/YuuLuo/spirenet/releases/tag/v2.2
[net-readme]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/README.md#L17-L42
[net-train]: https://github.com/YuuLuo/spirenet/blob/192d5c650e8156481db515c67fc5fa182e6c7a13/docs/TRAINING.md#L42-L55
[zero-release]: https://github.com/void-echo/sls2-rl/releases/tag/weights-v1
[zero-meta]: https://github.com/void-echo/sls2-rl/releases/download/weights-v1/release_meta.json
[zero-encoder]: https://github.com/void-echo/sls2-rl/blob/7461ce4edffca286c81bf6e2ea2079d3a57557d3/rl/encode.py#L364-L390
[zero-paper]: https://github.com/void-echo/sls2-rl/blob/7461ce4edffca286c81bf6e2ea2079d3a57557d3/paper/SpireZero_manuscript.pdf
[zero-actions]: https://github.com/void-echo/sls2-rl/blob/7461ce4edffca286c81bf6e2ea2079d3a57557d3/engine/src/Sts2Headless/RunSimulator.Rl.cs#L247-L281
[zero-actor]: https://github.com/void-echo/sls2-rl/blob/7461ce4edffca286c81bf6e2ea2079d3a57557d3/rl/actors.py#L365-L390
[zero-collector]: https://github.com/void-echo/sls2-rl/blob/7461ce4edffca286c81bf6e2ea2079d3a57557d3/rl/train.py#L538-L589
[zero-protocol]: https://github.com/void-echo/sls2-rl/blob/7461ce4edffca286c81bf6e2ea2079d3a57557d3/engine/RL_PROTOCOL.md#L225-L254
[alpha]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/README.md#L1-L20
[alpha-train]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/docs/05_training_rewards_curriculum.md#L5-L17
[alpha-ablate]: https://github.com/hmty-CHEN/AlphaDefect-Public/tree/51b6ccba61d181740a040be0d76874a8f72ad544/results/ablation
[alpha-greedy]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/results/table3/table3_ironclad_r1_greedy.csv
[alpha-search]: https://github.com/hmty-CHEN/AlphaDefect-Public/blob/51b6ccba61d181740a040be0d76874a8f72ad544/results/table3/table3_ironclad_r1_search-boss-elite.csv
[restart]: https://github.com/HalfVulpes/sts2ai/blob/ab06220cd7409e35e242113533a9b51448cc6303/README.md#L63-L83
[restart-release]: https://github.com/HalfVulpes/sts2ai/releases/tag/v1.0
[shared-value]: https://github.com/shinnku-nikaidou/spire-zero/blob/fdbfe56b538d7b9323aa55ea25ab401b61a857d4/README.md#L3-L23
[beam]: https://github.com/Tianchen-tech/SpireNetFool/blob/b8c4219a1623b921cde4fdb4a9ec19bbcbccf3b4/README.md#L9-L23
[draft]: https://github.com/ekizior/expect-a-fight/blob/fbf59d6741f1dc102d9b829bbe1f6bb76d000ef9/docs/paper.pdf
[apoth]: https://github.com/StS-Apotheosis/sts-apotheosis.github.io/blob/151155499d42f0d9538db6ac8266a8ed286fe537/report-001.pdf
[alphasts]: https://github.com/MANGO1234/AlphaStS/blob/7c469e4eaacb5d2860fcd001386d9b3b5938989e/README.md#L1-L15
[spirerl]: https://github.com/temper-zhong/SpireRL/blob/526cad08ba6ab00c08c52bbc82a921f4b11a46f8/README.md#L7-L28
[balatro]: https://github.com/hugeson0235/BalatroNet/blob/3677172047d9e0473a38dcf5fd100642e8c4cacb/METHOD.md#L3-L35
[jackdaw]: https://github.com/TylerFlar/jackdaw-balatro/blob/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975/README.md#L10-L18
[schedule]: ../python/multispirenet/experiment.py
[evaluator]: ../python/multispirenet/evaluation.py
