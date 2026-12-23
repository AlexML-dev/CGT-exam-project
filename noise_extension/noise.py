"""Imperfect private monitoring for the MASD reproduction.

Noise model. In every round, each agent i observes the contribution of each other agent j
correctly with probability 1 - p. With probability p it perceives that contribution as 0
(defection). Agent i's payoff is computed from the joint action it perceived, and that
perceived joint action is also its next state. The other agents are not affected: each has
its own, independent observation. Actual actions are never changed, and an agent always
knows its own action.

The learners are those of the reproduction (learners.py, copied unchanged from the notebook).
A thin wrapper records what they do and changes no computation. With p = 0 this module
replays the reproduction exactly (see verify.py).
"""
import copy

import numpy as np

import learners as L


class _Tap:
    """Records, for the update of the current round, which trials were updated and, for the
    CoLF learners, in which of them the small learning rate was chosen."""

    def learning_rate(self, state, action, reward):
        if hasattr(self, "P"):    # CoLF and CK-CoLF: same test as CoLF.learning_rate, with the old P and S
            self.tap_low = np.abs(reward - self.P[self.trials, state, action]) > self.S[self.trials, state, action]
        return super().learning_rate(state, action, reward)

    def q_update(self, state, action, reward, next_state, mask=True):
        self.tap_updated = np.broadcast_to(np.asarray(mask, dtype=bool), self.trials.shape).copy()
        super().q_update(state, action, reward, next_state, mask)


class TQLearner(_Tap, L.QLearner): pass
class TCoLF(_Tap, L.CoLF): pass
class TCK(_Tap, L.CK): pass
class TCKCoLF(_Tap, L.CKCoLF): pass


# name -> (class, learning rate given to the learner). For the CoLF learners it is the small rate.
ALGORITHMS = {
    "Q-learning": (TQLearner, 0.1),
    "CoLF": (TCoLF, L.ALPHA_NS),
    "CK": (TCK, 0.1),
    "CK-CoLF": (TCKCoLF, L.ALPHA_NS),
    # fixed-rate comparators: CoLF's two rates are 0.1 and 0.4, so these bracket it from above
    "Q-learning a0.4": (TQLearner, 0.4),
    "CK a0.4": (TCK, 0.4),
}
COLF_TYPES = ("CoLF", "CK-CoLF")

N, M, K, GAMMA = 3, 3, 2 / 3, 0.95     # main setting of the paper
BLOCK = L.BLOCK                        # 1000 steps
T = L.N_TRIALS                         # 100 trials per seed


class World:
    """One experiment: N agents in self-play, 100 trials in lock-step, as in the reproduction."""

    def __init__(self, algorithm: str, seed: int):
        learner_class, alpha = ALGORITHMS[algorithm]
        self.algorithm = algorithm
        self.game = L.get_masd_payoffs(N, M, K)
        q_init = self.game.max() / (1 - GAMMA)
        self.rng = np.random.default_rng(seed)                 # the learners' generator, as in the reproduction
        self.agents = [learner_class(N, M + 1, self.rng, alpha=alpha, gamma=GAMMA, q_init=q_init) for _ in range(N)]
        self.payoff_of = [self.game[..., i].reshape(-1) for i in range(N)]    # payoff of agent i by state number
        self.t = 0                                             # global step counter (drives epsilon)

    def branch(self):
        """Independent copy of the whole state, including the learners' generator."""
        return copy.deepcopy(self)

    def run(self, n_steps: int, p: float = 0.0, noise_seed=None, probe=None, force: bool = False,
            per_step: bool = False) -> dict:
        """Plays n_steps rounds with misperception probability p.

        probe: optional (observer, observed) pair. The observer's update in the first round of this call is
               recorded (was there an update, which rate, its Q-table afterwards).
        force: with probe, turn that one observation, in that first round only, into a perceived defection.
        per_step: also return the total actual contribution of every trial at every step.
        """
        assert n_steps % BLOCK == 0
        n_blocks = n_steps // BLOCK
        noise_rng = np.random.default_rng(noise_seed) if p > 0 else None    # separate from the learners' generator
        diagonal = np.arange(N)
        colf = self.algorithm in COLF_TYPES

        actual = np.zeros((T, n_blocks))       # fraction of all units actually contributed
        perceived = np.zeros((T, n_blocks))    # fraction the agents believe was contributed (mean over agents)
        received = np.zeros((T, n_blocks))     # payoff the agents received (mean over agents)
        full = np.zeros((T, n_blocks))         # share of steps with full actual cooperation
        rate = np.zeros((n_blocks, 4))         # CoLF learners: updates counted as [erroneous & small rate, erroneous, correct & small rate, correct]
        steps = np.zeros((n_steps, T), dtype=np.uint8) if per_step else None
        first = {}

        for s in range(n_steps):
            b = s // BLOCK
            joint = np.stack([agent.act(self.t) for agent in self.agents], axis=1)    # actual joint action (T, N)

            flips = None
            if p > 0:
                flips = noise_rng.random((T, N, N)) < p        # flips[trial, observer, observed]
                flips[:, diagonal, diagonal] = False           # own action is always known
            if force and s == 0:
                flips = np.zeros((T, N, N), dtype=bool) if flips is None else flips
                flips[:, probe[0], probe[1]] = True

            seen_total = 0.0
            for i, agent in enumerate(self.agents):
                if flips is None:
                    seen, wrong = joint, np.zeros(T, dtype=bool)
                else:
                    seen = np.where(flips[:, i, :], 0, joint)                       # perceived joint action of agent i
                    wrong = np.any(flips[:, i, :] & (joint > 0), axis=1)            # an observation really changed
                reward = self.payoff_of[i][seen @ agent.powers]                     # payoff from what was perceived
                agent.tap_updated = np.zeros(T, dtype=bool)
                agent.update(seen, reward)

                received[:, b] += reward
                seen_total = seen_total + seen.sum(axis=1)
                if colf:
                    updated, low = agent.tap_updated, getattr(agent, "tap_low", np.zeros(T, dtype=bool))
                    rate[b] += [np.sum(updated & wrong & low), np.sum(updated & wrong),
                                np.sum(updated & ~wrong & low), np.sum(updated & ~wrong)]
                if s == 0 and probe is not None and i == probe[0]:
                    first["updated"] = agent.tap_updated.copy()
                    first["low"] = getattr(agent, "tap_low", np.zeros(T, dtype=bool)).copy()
                    first["Q"] = agent.Q.copy()

            total = joint.sum(axis=1)
            actual[:, b] += total
            perceived[:, b] += seen_total
            full[:, b] += total == N * M
            if per_step:
                steps[s] = total
            self.t += 1

        out = {"actual": actual / (BLOCK * N * M), "perceived": perceived / (BLOCK * N * N * M),
               "received": received / (BLOCK * N), "full": full / BLOCK, "final_joint_action": joint}
        if colf:
            out["rate"] = rate
        if per_step:
            out["steps"] = steps
        if probe is not None:
            out.update({f"first_{k}": v for k, v in first.items()})
        return out
