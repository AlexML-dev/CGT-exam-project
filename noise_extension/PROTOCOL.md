# Protocol: cooperation under imperfect private monitoring

Written on 2026-12-22, before any experiment with noise was run. Deviations are listed at the end.

## 1. Question
The reproduced paper assumes that every agent sees the joint action of the previous round correctly.
Its two principles are motivated by misleading payoffs: CoLF is meant to discount payoffs that are
unexpected, CK to wait until the others have reacted. Both were tested only where the misleading
payoffs come from other agents' learning. This extension asks what happens when the observation itself
is wrong.

Two research questions:
- **RQ1 (emergence).** Can cooperation emerge when observation noise is present throughout learning?
- **RQ2 (survival and recovery).** Can cooperation that was established without noise survive when
  noise is introduced, and how quickly does it return once the noise is removed?

Across both: does CoLF's adaptive learning rate give any inherent robustness against erroneous feedback?

## 2. Noise model
In every round, each agent i observes the contribution of each other agent j correctly with probability
1 - p, independently for every ordered pair (i, j) and every round. With probability p it perceives that
contribution as 0. An error only has an effect when agent j actually contributed something.

- Agent i's payoff is the MASD payoff of the joint action it perceived.
- That perceived joint action is also agent i's next state, so the agents' states can differ (private monitoring).
- The observed agent is not affected. Its own payoff comes from its own, independent observation.
- Actual actions are never changed. An agent always knows its own action.
- The error is one-sided: defection is never perceived as cooperation.

With N = 3, the chance that a given agent misperceives at least one other is about 2p per round, and the
chance that some agent does is about 6p. If everybody fully cooperates, one misperceived partner lowers
the observer's payoff from 1 to 0, so the expected received payoff under full cooperation is 1 - 2p.

## 3. Setting and learners
- Game: the paper's main setting, N = 3, M = 3, k = 2/3, discount factor 0.95.
- Learners: Q-learning, CoLF, CK, CK-CoLF, taken unchanged from the reproduction notebook (`learners.py`).
  All parameters as in the reproduction (learning rate 0.1; CoLF rates 0.1 and 0.4; same exploration).
- Two comparators: Q-learning and CK with the fixed rate 0.4. CoLF switches between 0.1 and 0.4, so any
  difference between CoLF and Q-learning at 0.1 could be an effect of a higher average rate and not of
  adaptivity. The fixed 0.4 runs bracket CoLF from the other side.
- Self-play, 100 trials per seed, 5 seeds (0 to 4), so 500 trials per condition. The noise uses its own
  random generator, so the learners' random stream is the reproduction's.
- A sixth seed (100) is used only for a short smoke test of the code and is excluded from all results.

## 4. Quantities recorded
Every run records, per trial and per block of 1,000 steps:
- **Actual cooperation:** fraction of all units actually contributed. Without noise this equals the average payoff.
- **Perceived cooperation:** fraction the agents believe was contributed, averaged over agents.
- **Received payoff:** the payoff the agents were given (computed from their perceptions), averaged over agents.
- **Full cooperation:** share of steps in which every agent actually contributed everything.
- For CoLF and CK-CoLF: for updates made from an erroneous observation and for updates made from a
  correct one, how often the small learning rate was chosen.

## 5. Experiments
**E1, noise throughout learning (RQ1).** Fresh learners, 300,000 steps, constant p in
{0, 0.001, 0.01, 0.03, 0.1}. p = 0 is the control. Outcome: actual cooperation and share of trials in
full cooperation over the last 10,000 steps, and the full learning curves.

**E2, noise switched on and off (RQ2).** Phase A: 200,000 steps without noise. The state at the end of
phase A is copied, and each copy continues with phase B (50,000 steps at p in {0, 0.001, 0.01, 0.1}) and
phase C (50,000 steps without noise). The p = 0 copy is the control and shows what would have happened
without the intervention. Outcomes, for trials that were in full cooperation during the whole last
block of phase A ("established"):
- survival: actual cooperation over the last 10,000 steps of phase B;
- recovery level: actual cooperation over the last 10,000 steps of phase C;
- recovery time: steps after the noise is removed until the first block with actual cooperation of at
  least 0.99; trials that never reach it within phase C count as not recovered.

**E3, one isolated erroneous observation.** From the same end-of-phase-A state, two copies run for
20,000 further steps without noise. In one of them, in the first round only, agent 0 perceives agent 1's
contribution as 0. The other copy is the exact counterfactual: both use the same random numbers, so any
difference between them is caused by that single observation. Analysed for established trials:
- share of trials in which actual behaviour ever departs from the counterfactual;
- units of contribution lost (counterfactual minus shocked, summed over the 20,000 steps);
- time until behaviour is back to the counterfactual for good, and share of trials that never return;
- how far the single observation moved agent 0's Q-table, and, for the CoLF learners, whether the small
  rate was applied to it.

## 6. Hypotheses, stated before the runs
- **H1.** Cooperation at the end of E1 falls as p grows, for every learner.
- **H2 (mechanism).** If CoLF discounts erroneous feedback, the small rate must be chosen more often for
  erroneous observations than for correct ones. Expected from the rule: true at small p, and weaker at
  large p, because frequent errors raise the learner's running estimate of normal deviation.
- **H3 (outcome).** If that discounting gives robustness, the cooperation lost to noise (each learner
  measured against its own p = 0 control) must be smaller for CoLF than for Q-learning with either
  fixed rate, and smaller for CK-CoLF than for CK with either fixed rate. No direction is predicted:
  the rate only governs how far a payoff moves a value, while a misperception also puts the agent in a
  different state, which the rate does not touch.
- **H4.** No prediction is made on whether CK's advantage over Q-learning persists under noise. This is exploratory.

## 7. Analysis
- A seed's value is the mean over its 100 trials. Reported: mean over the 5 seeds with the standard
  error over seeds.
- Loss to noise: value at p minus value at p = 0, per seed, same learner. Comparisons between learners
  use the per-seed difference of these losses (paired by seed), reported with its standard error.
- With 5 seeds only large effects can be established. Differences within two standard errors are
  reported as not shown.
- No learner parameter is tuned for the noisy setting.

## 8. Checks
- With p = 0 and seed 0 the extension must reproduce the stored results of the reproduction: identical
  final joint action in all 100 trials, payoff curves equal to rounding error (`verify.py`). Passed for
  all six learner settings before the noisy runs.
- Without noise, actual cooperation, perceived cooperation and received payoff must coincide. Passed.

## 9. Limits fixed by this design
- One game size and one form of error (cooperation seen as defection, perceived as a contribution of 0).
- The learners keep their schedules: exploration has ended and learning rates have decayed by the time
  noise starts in E2 and E3. That is the situation the paper's learners would be in, but it is one of
  several possible ones.
- Results concern self-play.

## 10. Deviations from this protocol
Written on 2026-12-22 after the runs. The design, the levels, the seeds and the learners were run as planned.

Clarifications of wording:
- E1 "share of trials in full cooperation" is reported as the share of steps in full actual cooperation
  over the last 10,000 steps, averaged over trials.
- Recovery time is measured in blocks of 1,000 steps and is reported for the trials that were below 0.99
  in the last 1,000 steps of phase B. A time of 0 means the first block after removal was already at 0.99.
- E3 "back to the counterfactual for good" is the last step at which the joint contribution differs from
  the counterfactual. "Never back" means a difference within the last 1,000 of the 20,000 steps.

Added after the results were seen (descriptive, not planned tests):
- the check that perceived cooperation and received payoff follow from actual cooperation by a fixed formula;
- actual cooperation in the first 1,000 steps of phase B;
- in E3, the share of trials whose joint action differs in the round right after the error, and the median loss;
- the split of the rate-choice shares into "whole run" and "last 50,000 steps" in E1;
- the paired comparison of the CoLF learners with the fixed-rate learners in E2 (planned for E1 only).

Not done: no statistical test beyond the two-standard-error rule of section 7.

The smoke test of the code (seed 100, runs shortened by a factor of 10) is in `results_smoke/` and
`figures_smoke/`. It is not a result.
