"""Runs the experiments of PROTOCOL.md and stores one .npz file per task in results/.

Usage:  python run_experiments.py [--workers 12] [--smoke]

A task whose file already exists is skipped, so an interrupted run can simply be started again.
--smoke runs a shortened version on seed 100 into results_smoke/ to test the code. It is not a result.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per process, the processes run in parallel
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent

SEEDS = [0, 1, 2, 3, 4]
E1_LEVELS = [0.0, 0.001, 0.01, 0.03, 0.1]
E1_STEPS = 300_000
E2_LEVELS = [0.0, 0.001, 0.01, 0.1]
A_STEPS, B_STEPS, C_STEPS = 200_000, 50_000, 50_000
E3_STEPS = 20_000
PROBE = (0, 1)      # E3: agent 0 misperceives agent 1


def file_name(*parts):
    return "_".join(str(p).replace(" ", "-") for p in parts) + ".npz"


def run_e1(algorithm, seed, level, steps, out_dir):
    from noise import World
    out = World(algorithm, seed).run(steps, p=level, noise_seed=[seed, 1, E1_LEVELS.index(level)])
    np.savez_compressed(out_dir / file_name("e1", algorithm, f"p{level}", f"s{seed}"), **out)


def run_e2_e3(algorithm, seed, a_steps, b_steps, c_steps, e3_steps, out_dir):
    from noise import World
    world = World(algorithm, seed)
    phase_a = world.run(a_steps)
    save = {f"A_{k}": v for k, v in phase_a.items()}
    save["established"] = phase_a["full"][:, -1] == 1.0      # full cooperation in every step of the last block of A

    for index, level in enumerate(E2_LEVELS):                # E2: noise on (phase B), then off (phase C)
        copy = world.branch()
        phase_b = copy.run(b_steps, p=level, noise_seed=[seed, 2, index])
        phase_c = copy.run(c_steps)
        for k in ("actual", "perceived", "received", "full"):
            save[f"p{level}_{k}"] = np.concatenate([phase_b[k], phase_c[k]], axis=1)
        if "rate" in phase_b:
            save[f"p{level}_rate"] = phase_b["rate"]

    control = world.branch().run(e3_steps, probe=PROBE, per_step=True)              # E3: exact counterfactual
    shocked = world.branch().run(e3_steps, probe=PROBE, force=True, per_step=True)  # one erroneous observation
    save["e3_control_steps"] = control["steps"]
    save["e3_shocked_steps"] = shocked["steps"]
    save["e3_updated"] = shocked["first_updated"]
    save["e3_low"] = shocked["first_low"]
    save["e3_dq"] = np.abs(shocked["first_Q"] - control["first_Q"]).max(axis=(1, 2))   # largest change of a Q-value
    np.savez_compressed(out_dir / file_name("e2e3", algorithm, f"s{seed}"), **save)


def work(task):
    start = time.time()
    kind, args, target = task
    if target.exists():
        return f"skip {target.name}"
    (run_e1 if kind == "e1" else run_e2_e3)(*args)
    return f"done {target.name} ({time.time() - start:.0f} s)"


def lower_priority():
    try:      # Windows: below-normal priority, so the machine stays usable while the runs go on
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def main():
    from noise import ALGORITHMS
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()

    if options.smoke:
        out_dir, seeds, scale = HERE / "results_smoke", [100], 10
    else:
        out_dir, seeds, scale = HERE / "results", SEEDS, 1
    out_dir.mkdir(exist_ok=True)

    tasks = []
    for algorithm in ALGORITHMS:
        for seed in seeds:
            tasks.append(("e2e3", (algorithm, seed, A_STEPS // scale, B_STEPS // scale, C_STEPS // scale,
                                   E3_STEPS // scale, out_dir), out_dir / file_name("e2e3", algorithm, f"s{seed}")))
            for level in E1_LEVELS:
                tasks.append(("e1", (algorithm, seed, level, E1_STEPS // scale, out_dir),
                              out_dir / file_name("e1", algorithm, f"p{level}", f"s{seed}")))

    start = time.time()
    with mp.Pool(options.workers, initializer=lower_priority) as pool:
        for i, message in enumerate(pool.imap_unordered(work, tasks), 1):
            print(f"[{i}/{len(tasks)}] {message}   elapsed {(time.time() - start) / 60:.1f} min", flush=True)
    print("ALL TASKS FINISHED", flush=True)


if __name__ == "__main__":
    main()
