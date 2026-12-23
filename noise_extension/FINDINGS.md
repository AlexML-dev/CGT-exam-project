# Findings: cooperation under imperfect private monitoring

Run on 2026-12-22. Protocol: `PROTOCOL.md` (written before the runs). All numbers below are copied from
`summary.txt`, which `analyze.py` computes from the stored runs in `results/`. Values are the mean over
5 seeds (100 trials each) ± the standard error over seeds.

Setting: the paper's main game (3 agents, 3 units each, k = 2/3, discount 0.95), learners unchanged from
the reproduction. In every round each agent sees each other agent's contribution as 0 with probability p,
is paid according to what it saw, and uses what it saw as its next state. Actual actions are never changed.

"Q (0.1)" and "CK (0.1)" are the learners of the reproduction. "Q (0.4)" and "CK (0.4)" are the same
learners with the fixed rate 0.4. CoLF switches between 0.1 and 0.4, so the two fixed rates bracket it.

## 0. Checks
- With p = 0 and seed 0 the extension replays the reproduction's stored results: identical final joint
  action in all 100 trials for all six learner settings, payoff curves equal to 3e-14 (`verify.py`).
- The three recorded quantities behave as they must. Errors are independent of the actions, so
  perceived cooperation = actual × (1 − 2p/3) and received payoff = actual × (1 − 2p). The largest
  deviation from these formulas over all runs of E1 is 0.0001 and 0.0002.

This identity matters for reading everything else: **the direct cost of the noise is small (2% of payoff at
p = 0.01, 20% at p = 0.1). Any larger loss is a change in what the agents actually do.**

## 1. RQ1: can cooperation emerge when noise is present throughout learning?
Actual cooperation over the last 10,000 of 300,000 steps (figure `fig_e1_dose_response`, curves in
`fig_e1_learning_curves`):

| learner | p = 0 | 0.001 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|---|
| Q (0.1) | 0.923 ± 0.008 | 0.877 ± 0.010 | 0.615 ± 0.015 | 0.255 ± 0.019 | 0.063 ± 0.007 |
| CoLF | 0.882 ± 0.008 | 0.881 ± 0.011 | 0.702 ± 0.008 | 0.410 ± 0.008 | 0.163 ± 0.012 |
| CK (0.1) | 1.000 ± 0.000 | 0.994 ± 0.000 | 0.871 ± 0.011 | 0.258 ± 0.006 | 0.205 ± 0.002 |
| CK-CoLF | 0.987 ± 0.002 | 0.979 ± 0.002 | 0.869 ± 0.003 | 0.591 ± 0.010 | 0.146 ± 0.005 |
| Q (0.4) | 0.801 ± 0.007 | 0.636 ± 0.013 | 0.289 ± 0.014 | 0.148 ± 0.005 | 0.042 ± 0.003 |
| CK (0.4) | 0.982 ± 0.003 | 0.925 ± 0.007 | 0.348 ± 0.009 | 0.168 ± 0.007 | 0.058 ± 0.005 |

- Cooperation falls with p for every learner (H1 holds).
- One error per thousand observations is tolerated by the four learners of the paper (largest loss:
  Q-learning, 0.046 ± 0.008).
- At p = 0.01 the payoff lost directly to the noise is 2%, but actual cooperation is lower by 0.308
  (Q-learning), 0.180 (CoLF), 0.129 (CK) and 0.117 (CK-CoLF).
- At p = 0.03 only CK-CoLF keeps a majority of the units contributed (0.591). At p = 0.1 no learner
  cooperates: all are at or below 0.205, under the level of random play (0.5), and the share of
  steps in full cooperation is 0.000 for every learner.
- CK against Q-learning (exploratory, H4): CK's advantage holds at p ≤ 0.01 (0.871 against 0.615 at
  p = 0.01), is absent at p = 0.03 (0.258 against 0.255) and is 0.14 at p = 0.1, where both are low.
- Not every curve is flat at 300,000 steps: CK at p = 0.01 is still rising, CK at p = 0.03 and 0.1 and
  Q-learning at p = 0.1 are still falling slowly. The values are those of the protocol's horizon.

## 2. RQ2: does established cooperation survive noise, and how fast does it return?
200,000 steps without noise, then 50,000 with noise, then 50,000 without. Trials that were in full
cooperation before the noise ("established": Q 344, CoLF 322, CK 500, CK-CoLF 475 of 500), each compared
with its own copy that never received noise (that copy stays at 1.000 throughout). Figures
`fig_e2_survival_recovery` and `fig_e2_actual_perceived_received`.

Actual cooperation of established trials:

| learner | first 1,000 steps of noise, p = 0.01 | end of noise, p = 0.001 | end of noise, p = 0.01 | end of noise, p = 0.1 | after removal, p = 0.01 | after removal, p = 0.1 |
|---|---|---|---|---|---|---|
| Q (0.1) | 0.745 ± 0.010 | 0.985 ± 0.005 | 0.879 ± 0.009 | 0.303 ± 0.003 | 0.994 ± 0.002 | 0.863 ± 0.006 |
| CoLF | 0.738 ± 0.006 | 0.993 ± 0.000 | 0.936 ± 0.002 | 0.258 ± 0.007 | 1.000 ± 0.000 | 0.390 ± 0.019 |
| CK (0.1) | 0.591 ± 0.003 | 0.991 ± 0.001 | 0.919 ± 0.004 | 0.354 ± 0.001 | 1.000 ± 0.000 | 0.997 ± 0.001 |
| CK-CoLF | 0.557 ± 0.007 | 0.990 ± 0.000 | 0.904 ± 0.000 | 0.295 ± 0.002 | 1.000 ± 0.000 | 0.853 ± 0.007 |
| Q (0.4) | 0.777 ± 0.007 | 0.989 ± 0.003 | 0.912 ± 0.009 | 0.116 ± 0.010 | 0.991 ± 0.007 | 0.133 ± 0.017 |
| CK (0.4) | 0.596 ± 0.006 | 0.987 ± 0.000 | 0.890 ± 0.005 | 0.244 ± 0.004 | 1.000 ± 0.000 | 0.571 ± 0.012 |

("end" = last 10,000 steps of the phase.)

- **Survival.** Rare errors (p = 0.001) cost about 1% of cooperation. At p = 0.01 cooperation drops
  sharply when the noise starts (to 0.56 to 0.78 in the first 1,000 steps) and then climbs back while the
  noise is still on, to 0.88 to 0.94: the learners adapt to the errors. At p = 0.1 cooperation collapses to
  0.12 to 0.35 and is still falling when the noise is removed.
- **Recovery after p ≤ 0.01.** Complete for every learner, and the median disrupted trial is back within
  the first 1,000 steps after removal (97.8% or more of the disrupted trials recover; 100% for CoLF and CK,
  99.4% or more for CK-CoLF).
- **Recovery after p = 0.1.** Depends on the learner. Share of established trials that return to at
  least 0.99 cooperation within 50,000 steps: CK (0.1) 98.8%, CK-CoLF 61.7%, Q (0.1) 61.1%, CK (0.4) 31.3%,
  CoLF 11.6%, Q (0.4) 3.2%. For the four learners of the paper the median time of the trials that recover is 1,000 to 2,000 steps. The others settle
  on a lower level and stay there (Q (0.1) is the only learner still rising at the end of the window).
  The damage is in what was learned during the noise, since nothing else differs from the control.

## 3. One isolated erroneous observation
From established cooperation, agent 0 sees agent 1 defect once. The comparison is with an exact copy of
the same trial without the error, so every difference is caused by that one observation
(figure `fig_e3_single_error`).

| learner | trials | behaviour changed | units lost: mean | median | median duration (steps) | longest | never back within 20,000 steps |
|---|---|---|---|---|---|---|---|
| Q (0.1) | 344 | 82.6% | 364 | 55 | 17 | 5,575 | 0% |
| CoLF | 322 | 82.9% | 251 | 76 | 23 | 1,298 | 0% |
| CK (0.1) | 500 | 78.2% | 555 | 184 | 59 | 1,360 | 0% |
| CK-CoLF | 475 | 74.1% | 591 | 197 | 66 | 1,333 | 0% |
| Q (0.4) | 219 | 70.8% | 957 | 45 | 18 | 20,000 | 0.5% |
| CK (0.4) | 450 | 80.7% | 855 | 204 | 56 | 20,000 | 0.4% |

(Full cooperation is 9 units per round, so a loss of 251 units equals 28 rounds without any contribution.)

- A single misperception disturbs actual behaviour in 71% to 83% of the trials, and in all of them but one
  the joint action already differs in the very next round.
- The disturbance is transient for the four learners of the paper: every trial returns to the behaviour
  of its undisturbed copy. With the fixed rate 0.4, about 1 trial in 200 does not return.
- The two CK learners take about three times longer to return than Q-learning and CoLF (median 59 and 66
  steps against 17 and 23) and lose about three times more in the median.
- The means are dominated by a few long episodes (largest single loss: 34,092 units for Q (0.1)).

## 4. Does CoLF's adaptive rate give robustness against erroneous feedback?
**The rule does what it is meant to do, as long as errors are rare** (H2 holds; figure `fig_colf_rate_choice`).
Share of updates made with the small rate:

| | p | after an erroneous observation | after a correct one |
|---|---|---|---|
| CoLF, noise on established behaviour | 0.001 | 99.5% | 1.0% |
| | 0.01 | 98.1% | 5.3% |
| | 0.1 | 68.7% | 27.5% |
| CK-CoLF, noise on established behaviour | 0.001 | 99.1% | 1.8% |
| | 0.01 | 97.3% | 7.0% |
| | 0.1 | 58.4% | 41.4% |
| CoLF, noise throughout learning | 0.001 / 0.01 / 0.03 / 0.1 | 96.2% / 94.2% / 89.1% / 73.9% | 6.1% / 10.0% / 13.8% / 14.8% |
| CK-CoLF, noise throughout learning | 0.001 / 0.01 / 0.03 / 0.1 | 96.8% / 94.9% / 87.9% / 63.8% | 5.5% / 10.3% / 19.6% / 21.5% |

In the isolated-error experiment the small rate was applied to the erroneous observation in 100% of the
established trials of both CoLF learners. At p = 0.1 the separation is largely gone, as predicted: frequent
errors raise the learner's own estimate of how much payoffs normally deviate.

**Whether this turns into more cooperation depends on the situation** (H3: mixed). Advantage = cooperation
lost by the fixed-rate learner minus cooperation lost by the CoLF learner, each against its own noise-free
control, paired by seed. Positive means the CoLF learner lost less. Bold = larger than two standard errors.

| comparison | E1, p = 0.001 | 0.01 | 0.03 | 0.1 |
|---|---|---|---|---|
| CoLF vs Q (0.1) | +0.045 ± 0.024 | **+0.128 ± 0.023** | **+0.196 ± 0.016** | **+0.142 ± 0.023** |
| CoLF vs Q (0.4) | **+0.164 ± 0.033** | **+0.333 ± 0.020** | **+0.182 ± 0.012** | **+0.040 ± 0.016** |
| CK-CoLF vs CK (0.1) | −0.002 ± 0.002 | +0.012 ± 0.014 | **+0.346 ± 0.013** | **−0.046 ± 0.005** |
| CK-CoLF vs CK (0.4) | **+0.049 ± 0.008** | **+0.516 ± 0.011** | **+0.418 ± 0.009** | **+0.083 ± 0.009** |

| comparison (E2, established trials) | during noise, p = 0.01 | during noise, p = 0.1 | after removal, p = 0.1 |
|---|---|---|---|
| CoLF vs Q (0.1) | **+0.058 ± 0.010** | **−0.045 ± 0.009** | **−0.474 ± 0.017** |
| CoLF vs Q (0.4) | **+0.024 ± 0.010** | **+0.142 ± 0.012** | **+0.257 ± 0.030** |
| CK-CoLF vs CK (0.1) | **−0.015 ± 0.004** | **−0.059 ± 0.003** | **−0.144 ± 0.007** |
| CK-CoLF vs CK (0.4) | **+0.013 ± 0.005** | **+0.051 ± 0.003** | **+0.283 ± 0.014** |

- **While learning under noise (E1), yes.** CoLF loses less cooperation than Q-learning with either fixed
  rate at p = 0.01, 0.03 and 0.1. Because it beats both the smaller and the larger fixed rate, the
  advantage cannot be an effect of its average rate; it comes from choosing the rate per update. For
  CK-CoLF the same holds at p = 0.03 only; at p ≤ 0.01 it equals CK (0.1), and at p = 0.1 it is slightly worse.
- **For established cooperation under heavy noise (E2, p = 0.1), no.** Both CoLF learners end between their
  two fixed-rate versions, as a learner with an intermediate fixed rate would, and far below the 0.1 versions
  after the noise is removed (CoLF 0.390 against 0.863; CK-CoLF 0.853 against 0.997). This is the range in
  which the rule no longer separates erroneous from correct payoffs.
- **Against a single error, no protection of behaviour.** CoLF applied the small rate every time, and its
  behaviour changed as often as Q-learning's (82.9% against 82.6%), in the very next round. The reason is
  structural: the misperceived joint action is also the agent's next state, and the agent then acts as it
  has learned to act after a defection. The learning rate limits how far one payoff moves a value. It has
  no influence on which state the agent believes it is in.

## 5. Limits
- One game size, one kind of error (cooperation seen as defection), self-play, 5 seeds.
- The learners keep the paper's schedules. When noise starts in E2 and E3, exploration has ended and the
  learning rates of the often-visited entries have decayed, so the learners are slow to change what they
  know about cooperation and fast in the rarely visited states the errors lead them into.
- "Established" trials are a different share of the trials for each learner (64% for CoLF, 100% for CK),
  so the E2 and E3 comparisons between learners are between selected groups. `summary.txt` also lists E2
  for all trials; the ordering of the learners is the same there, except that Q (0.1) and CK-CoLF, which
  are close to each other, change places.
- At p = 0.1 the noise phase of E2 had not reached a steady level after 50,000 steps, and recovery was
  followed for 50,000 steps only.
- Things added to the analysis after the results were seen are listed in `PROTOCOL.md`, section 10.

## 6. How to reproduce
From the `noise_extension` folder of the repository, with the Python environment of the reproduction (Python 3.12, numpy, matplotlib):

```
python extract_learners.py ../reproduction.ipynb "<label>"    # rebuilds learners.py from the notebook
python verify.py ../results                                   # p = 0 must replay the reproduction (about 6 minutes)
python run_experiments.py --workers 12                        # 180 runs, about 45 minutes on 12 workers; skips runs already in results/
python analyze.py                                             # writes summary.txt and figures/
```

`learners.py` is generated from the notebook and must not be edited by hand. The noise uses its own seeded
random generator (`[seed, experiment, level]`), so a rerun gives the same files.
