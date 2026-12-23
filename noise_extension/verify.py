"""Checks that the extension without noise replays the reproduction exactly.

Usage:  python verify.py <path to the repo's results folder>

For every algorithm, runs seed 0 with p = 0 for 200,000 steps and compares with the stored result of
the reproduction (same setting, same seed): the final joint action of all 100 trials must be identical
and the payoff curve must agree to rounding error. Also checks that, without noise, the three recorded
quantities (actual cooperation, perceived cooperation, received payoff) coincide.
"""
import sys
import time
from pathlib import Path

import numpy as np

from noise import World

STORED = {
    "Q-learning": "fig4a_Q_alpha0.1", "CoLF": "fig4c_CoLF", "CK": "fig4b_CK_alpha0.1", "CK-CoLF": "fig4d_CKCoLF",
    "Q-learning a0.4": "fig4a_Q_alpha0.4", "CK a0.4": "fig4b_CK_alpha0.4",
}
results_dir = Path(sys.argv[1])
ok = True
for algorithm, name in STORED.items():
    start = time.time()
    out = World(algorithm, seed=0).run(200_000)
    stored = np.load(results_dir / f"{name}.npz", allow_pickle=False)
    same_final = np.array_equal(out["final_joint_action"], stored["final_joint_action"])
    max_diff = float(np.abs(out["received"] - stored["avg_payoff"]).max())
    identity = float(max(np.abs(out["actual"] - out["received"]).max(), np.abs(out["actual"] - out["perceived"]).max()))
    passed = same_final and max_diff < 1e-9 and identity < 1e-9
    ok &= passed
    print(f"{algorithm:16s} final joint action identical: {same_final}   max payoff difference: {max_diff:.1e}   "
          f"actual = perceived = received: {identity < 1e-9}   {'PASS' if passed else 'FAIL'}   ({time.time() - start:.0f} s)")
print("ALL PASS" if ok else "FAILED")
sys.exit(0 if ok else 1)
