"""Turns the stored runs into the numbers of FINDINGS.md (summary.txt) and the figures.

Usage:  python analyze.py [results folder] [output folder]
Defaults: results/ and figures/ next to this file. Every number in summary.txt is computed here.
"""
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "figures"
OUT.mkdir(exist_ok=True)

MAIN = ["Q-learning", "CoLF", "CK", "CK-CoLF"]
EXTRA = ["Q-learning a0.4", "CK a0.4"]
ALL = MAIN + EXTRA
LABEL = {"Q-learning": "Q-learning (0.1)", "CoLF": "CoLF", "CK": "CK (0.1)", "CK-CoLF": "CK-CoLF",
         "Q-learning a0.4": "Q-learning (0.4)", "CK a0.4": "CK (0.4)"}
E1_LEVELS = [0.0, 0.001, 0.01, 0.03, 0.1]
E2_LEVELS = [0.0, 0.001, 0.01, 0.1]
WINDOW = 10            # blocks (10,000 steps) used for "at the end of"
UNITS = 9              # N * M
RECOVERED = 0.99

# colours: fixed categorical order for the four learners; a fixed-rate comparator keeps its learner's
# colour and is drawn dashed with an open marker
COLOR = {"Q-learning": "#257de0", "CoLF": "#f47230", "CK": "#00b894", "CK-CoLF": "#f2a600",
         "Q-learning a0.4": "#257de0", "CK a0.4": "#00b894"}
STYLE = {a: ("-" if a in MAIN else "--") for a in ALL}
MARKER = {"Q-learning": "o", "CoLF": "s", "CK": "^", "CK-CoLF": "D", "Q-learning a0.4": "o", "CK a0.4": "^"}
LEVEL_COLOR = {0.0: "#191919", 0.001: "#84b9f3", 0.01: "#519ced", 0.03: "#257de0", 0.1: "#0e3d7e"}
MEASURE = {"actual": ("#ee7fac", "-", "actual cooperation"), "perceived": ("#008a17", "--", "perceived cooperation"),
           "received": ("#6a4ce2", ":", "received payoff")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6,
                     "lines.markersize": 4.5, "legend.frameon": False, "axes.titlesize": 9, "pdf.fonttype": 42})

sys.stdout.reconfigure(encoding="utf-8")
ALL_TRIALS = os.environ.get("ANALYZE_ALL_TRIALS") == "1"     # code test only: treat every trial as established
lines = []


def out(text=""):
    print(text)
    lines.append(text)


def name(*parts):
    return "_".join(str(p).replace(" ", "-") for p in parts) + ".npz"


SEEDS = sorted({int(re.search(r"_s(\d+)\.npz$", f.name).group(1)) for f in RESULTS.glob("e2e3_*.npz")})


def mean_se(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    return values.mean(), (values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan)


def fmt(values, digits=3):
    m, se = mean_se(values)
    return f"{m:.{digits}f} ± {se:.{digits}f}"


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


out(f"Results folder: {RESULTS.name}/")
out(f"Seeds: {SEEDS} ({len(SEEDS)} seeds x 100 trials). Values are mean ± standard error over seeds.")

# ------------------------------------------------------------------------------------------------ E1
e1 = {(a, p): [np.load(RESULTS / name("e1", a, f"p{p}", f"s{s}")) for s in SEEDS] for a in ALL for p in E1_LEVELS}


def e1_end(a, p, key):
    """Per seed: mean over trials of the last WINDOW blocks."""
    return np.array([d[key][:, -WINDOW:].mean() for d in e1[a, p]])


out("\n=== E1: noise throughout learning (300,000 steps). Values over the last 10,000 steps ===")
for key, title in [("actual", "Actual cooperation"), ("full", "Share of steps in full actual cooperation"),
                   ("perceived", "Perceived cooperation"), ("received", "Received payoff")]:
    out(f"\n{title}")
    out(f"{'':20s}" + "".join(f"{'p=' + str(p):>18s}" for p in E1_LEVELS))
    for a in ALL:
        out(f"{LABEL[a]:20s}" + "".join(f"{fmt(e1_end(a, p, key)):>18s}" for p in E1_LEVELS))

gap_seen = max(abs(e1_end(a, p, "perceived") - e1_end(a, p, "actual") * (1 - 2 * p / 3)).max() for a in ALL for p in E1_LEVELS)
gap_paid = max(abs(e1_end(a, p, "received") - e1_end(a, p, "actual") * (1 - 2 * p)).max() for a in ALL for p in E1_LEVELS)
out("\nMechanical part of the noise: errors are independent of the actions, so in expectation")
out("perceived = actual x (1 - 2p/3) and received = actual x (1 - 2p). Largest deviation from these two")
out(f"formulas over all learners, levels and seeds: perceived {gap_seen:.4f}, received {gap_paid:.4f}")

out("\nCooperation lost to noise = actual cooperation at p=0 minus at p, same learner, same seed")
out(f"{'':20s}" + "".join(f"{'p=' + str(p):>18s}" for p in E1_LEVELS[1:]))
for a in ALL:
    out(f"{LABEL[a]:20s}" + "".join(f"{fmt(e1_end(a, 0.0, 'actual') - e1_end(a, p, 'actual')):>18s}" for p in E1_LEVELS[1:]))

PAIRS = [("CoLF", "Q-learning"), ("CoLF", "Q-learning a0.4"), ("CK-CoLF", "CK"), ("CK-CoLF", "CK a0.4")]


def paired_table(loss, levels):
    """loss(a, p) -> per-seed loss. Prints (loss of the fixed-rate learner) - (loss of the CoLF learner)."""
    out(f"{'':34s}" + "".join(f"{'p=' + str(p):>20s}" for p in levels))
    for colf, fixed in PAIRS:
        cells = []
        for p in levels:
            d = loss(fixed, p) - loss(colf, p)
            m, se = mean_se(d)
            cells.append(f"{m:+.3f} ± {se:.3f}{' *' if abs(m) > 2 * se else '  '}")
        out(f"{LABEL[colf] + ' vs ' + LABEL[fixed]:34s}" + "".join(f"{c:>20s}" for c in cells))


out("\nAdvantage of the adaptive rate = loss of the fixed-rate learner minus loss of the CoLF learner, paired by seed")
out("(positive: the CoLF learner lost less cooperation to noise; * marks |mean| > 2 standard errors)")
paired_table(lambda a, p: e1_end(a, 0.0, "actual") - e1_end(a, p, "actual"), E1_LEVELS[1:])


def rate_shares(counter):
    """counter: [erroneous & small, erroneous, correct & small, correct] -> the two shares."""
    return (counter[0] / counter[1] if counter[1] else np.nan), (counter[2] / counter[3] if counter[3] else np.nan)


def rate_table(get, levels, label):
    out(f"\n{label}")
    out(f"{'':10s}{'p':>7s}{'small rate | erroneous':>26s}{'small rate | correct':>24s}{'erroneous updates':>20s}")
    table = {}
    for a in ("CoLF", "CK-CoLF"):
        for p in levels:
            counters = [get(a, p, i) for i in range(len(SEEDS))]
            shares = np.array([rate_shares(c) for c in counters])
            table[a, p] = shares
            out(f"{a:10s}{p:>7}{fmt(shares[:, 0]):>26s}{fmt(shares[:, 1]):>24s}{int(sum(c[1] for c in counters)):>20d}")
    return table


out("\n=== CoLF mechanism: how often the small rate (0.1) is applied to an update ===")
mech_e1 = rate_table(lambda a, p, i: e1[a, p][i]["rate"].sum(axis=0), E1_LEVELS[1:], "E1, whole run")
rate_table(lambda a, p, i: e1[a, p][i]["rate"][-50:].sum(axis=0), E1_LEVELS[1:], "E1, last 50,000 steps")

# figure: dose-response
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=True)
x = np.arange(len(E1_LEVELS))
for ax, (key, title) in zip(axes, [("actual", "Actual cooperation"), ("perceived", "Perceived cooperation"),
                                   ("received", "Received payoff")]):
    for a in ALL:
        stats = np.array([mean_se(e1_end(a, p, key)) for p in E1_LEVELS])
        ax.errorbar(x, stats[:, 0], yerr=stats[:, 1], color=COLOR[a], ls=STYLE[a], marker=MARKER[a],
                    mfc=COLOR[a] if a in MAIN else "white", capsize=2, label=LABEL[a])
    ax.set_title(title, loc="left")
    ax.set_xticks(x, [f"{p:g}" for p in E1_LEVELS])
    ax.set_xlabel("misperception probability p")
    ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("mean over the last 10,000 steps")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.17))
save(fig, "fig_e1_dose_response")

# figure: learning curves
fig, axes = plt.subplots(1, 4, figsize=(11, 2.7), sharey=True)
for ax, a in zip(axes, MAIN):
    for p in E1_LEVELS:
        curve = np.mean([d["actual"].mean(axis=0) for d in e1[a, p]], axis=0)
        ax.plot(np.arange(1, len(curve) + 1), curve, color=LEVEL_COLOR[p], lw=1.3, label=f"p = {p:g}")
    ax.set_title(a, loc="left")
    ax.set_xlabel("steps (thousands)")
    ax.set_ylim(-0.03, 1.03)
axes[0].set_ylabel("actual cooperation")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.12))
save(fig, "fig_e1_learning_curves")

# ------------------------------------------------------------------------------------------------ E2
e2 = {a: [np.load(RESULTS / name("e2e3", a, f"s{s}")) for s in SEEDS] for a in ALL}
n_bc = e2["CoLF"][0]["p0.0_actual"].shape[1]
n_b = n_bc // 2          # phase B and phase C have the same length
w = min(WINDOW, n_b)


def established(d):
    return np.ones(len(d["established"]), dtype=bool) if ALL_TRIALS else d["established"].astype(bool)


def e2_value(a, p, key, start, stop, only_established=True):
    """Per seed: mean over (established) trials of blocks start..stop of the B+C series."""
    values = []
    for d in e2[a]:
        sel = established(d) if only_established else np.ones(len(d["established"]), dtype=bool)
        values.append(d[f"p{p}_{key}"][sel, start:stop].mean() if sel.any() else np.nan)
    return np.array(values)


out("\n=== E2: 200,000 steps without noise, then 50,000 steps with noise (phase B), then 50,000 without (phase C) ===")
out("Established = trial in full cooperation in every step of the last 1,000 steps of the noise-free phase")
for a in ALL:
    out(f"{LABEL[a]:20s} established trials: {sum(int(established(d).sum()) for d in e2[a])} of {100 * len(SEEDS)}"
        f"   (share per seed {fmt([established(d).mean() for d in e2[a]])})")

for key, title in [("actual", "Actual cooperation"), ("perceived", "Perceived cooperation"), ("received", "Received payoff")]:
    out(f"\n{title} of established trials, last 10,000 steps of phase B (noise on)")
    out(f"{'':20s}" + "".join(f"{'p=' + str(p):>18s}" for p in E2_LEVELS))
    for a in ALL:
        out(f"{LABEL[a]:20s}" + "".join(f"{fmt(e2_value(a, p, key, n_b - w, n_b)):>18s}" for p in E2_LEVELS))

out("\nActual cooperation of established trials, first 1,000 steps of phase B (noise just switched on)")
out(f"{'':20s}" + "".join(f"{'p=' + str(p):>18s}" for p in E2_LEVELS))
for a in ALL:
    out(f"{LABEL[a]:20s}" + "".join(f"{fmt(e2_value(a, p, 'actual', 0, 1)):>18s}" for p in E2_LEVELS))

out("\nActual cooperation of established trials, last 10,000 steps of phase C (noise removed)")
out(f"{'':20s}" + "".join(f"{'p=' + str(p):>18s}" for p in E2_LEVELS))
for a in ALL:
    out(f"{LABEL[a]:20s}" + "".join(f"{fmt(e2_value(a, p, 'actual', n_bc - w, n_bc)):>18s}" for p in E2_LEVELS))

out("\nActual cooperation of ALL trials: end of the noise-free phase | end of phase B | end of phase C")
for a in ALL:
    start = fmt([d["A_actual"][:, -w:].mean() for d in e2[a]])
    out(f"{LABEL[a]:20s} start {start}")
    for p in E2_LEVELS:
        out(f"{'':20s} p={p:<6} B {fmt(e2_value(a, p, 'actual', n_b - w, n_b, False))}   C {fmt(e2_value(a, p, 'actual', n_bc - w, n_bc, False))}")

out("\nRecovery of established trials after the noise is removed (phase C)")
out("in full coop. = share whose last 1,000 steps of phase B were at least 0.99 actual cooperation;")
out("recovered = share that reached a 1,000-step block of at least 0.99 during phase C;")
out("disrupted = trials below 0.99 in the last 1,000 steps of phase B; their median recovery time counts the blocks before the first such block")
out(f"{'':20s}{'p':>7s}{'in full coop. end B':>22s}{'recovered in C':>18s}{'disrupted (n)':>15s}{'of them recovered':>20s}{'median time (steps)':>21s}")
for a in ALL:
    for p in E2_LEVELS:
        ok_end_b, recovered, n_disrupted, disrupted_recovered, times = [], [], 0, 0, []
        for d in e2[a]:
            sel = established(d)
            if not sel.any():
                continue
            series = d[f"p{p}_actual"][sel]
            good = series[:, n_b:] >= RECOVERED
            first = np.where(good.any(axis=1), good.argmax(axis=1), -1)       # first good block of phase C, -1 if none
            disrupted = series[:, n_b - 1] < RECOVERED
            ok_end_b.append(1 - disrupted.mean())
            recovered.append((first >= 0).mean())
            n_disrupted += int(disrupted.sum())
            disrupted_recovered += int((first[disrupted] >= 0).sum())
            times += list(first[disrupted & (first >= 0)] * 1000)
        share = f"{disrupted_recovered / n_disrupted:.3f}" if n_disrupted else "-"
        median = f"{np.median(times):.0f}" if times else "-"
        out(f"{LABEL[a]:20s}{p:>7}{fmt(ok_end_b):>22s}{fmt(recovered):>18s}{n_disrupted:>15d}{share:>20s}{median:>21s}")

out("\nAdvantage of the adaptive rate in E2, established trials (positive: the CoLF learner lost less; * = |mean| > 2 SE)")
out("Loss during noise = control branch minus noisy branch, last 10,000 steps of phase B")
paired_table(lambda a, p: e2_value(a, 0.0, "actual", n_b - w, n_b) - e2_value(a, p, "actual", n_b - w, n_b), E2_LEVELS[1:])
out("Loss after removal = control branch minus noisy branch, last 10,000 steps of phase C")
paired_table(lambda a, p: e2_value(a, 0.0, "actual", n_bc - w, n_bc) - e2_value(a, p, "actual", n_bc - w, n_bc), E2_LEVELS[1:])

mech_e2 = rate_table(lambda a, p, i: e2[a][i][f"p{p}_rate"].sum(axis=0), E2_LEVELS[1:],
                     "E2 phase B (noise switched on after 200,000 noise-free steps), all trials")


def pooled(a, p, key):
    """Mean curve over all established trials of all seeds."""
    return np.concatenate([d[f"p{p}_{key}"][established(d)] for d in e2[a]]).mean(axis=0)


steps_axis = np.arange(1, n_bc + 1)
fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.0), sharey=True, sharex=True)
for ax, a in zip(axes.ravel(), ALL):
    for p in E2_LEVELS:
        ax.plot(steps_axis, pooled(a, p, "actual"), color=LEVEL_COLOR[p], lw=1.3, label=f"p = {p:g}")
    ax.axvline(n_b, color=INK2, lw=0.8, ls=":")
    ax.set_title(LABEL[a], loc="left")
    ax.set_ylim(-0.03, 1.03)
fig.supxlabel("steps since noise was switched on (thousands)", fontsize=8, color=INK2)
for ax in axes[:, 0]:
    ax.set_ylabel("actual cooperation")
axes[0, 0].text(n_b + 1, 0.02, "noise removed", color=INK2, fontsize=7)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
save(fig, "fig_e2_survival_recovery")

fig, axes = plt.subplots(2, 4, figsize=(11, 4.8), sharey=True, sharex=True)
for row, p in zip(axes, [0.01, 0.1]):
    for ax, a in zip(row, MAIN):
        for key, (color, style, label) in MEASURE.items():
            ax.plot(steps_axis, pooled(a, p, key), color=color, ls=style, lw=1.5, label=label)
        ax.axvline(n_b, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"{a}, p = {p:g}", loc="left")
        ax.set_ylim(-0.03, 1.03)
fig.supxlabel("steps since noise was switched on (thousands)", fontsize=8, color=INK2)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
save(fig, "fig_e2_actual_perceived_received")

# ------------------------------------------------------------------------------------------------ E3
out("\n=== E3: one erroneous observation (agent 0 sees agent 1 defect once), against the exact counterfactual ===")
out("Established trials only. Loss = units contributed in the counterfactual minus in the shocked run, over all following steps.")
n_e3 = e2["CoLF"][0]["e3_control_steps"].shape[0]
out("next round = share whose joint action already differs in the round right after the erroneous observation")
out(f"{'':20s}{'trials':>8s}{'behaviour changed':>19s}{'next round':>12s}{'mean units lost':>17s}{'median':>8s}{'max units lost':>16s}"
    f"{'median duration':>17s}{'max duration':>14s}{'not back at end':>17s}{'max |dQ| (mean)':>17s}{'small rate':>12s}")
impulse = {}
for a in ALL:
    changed, lost, duration, not_back, dq, low, curves, next_round = [], [], [], [], [], [], [], []
    for d in e2[a]:
        sel = established(d)
        if not sel.any():
            continue
        delta = d["e3_control_steps"][:, sel].astype(int) - d["e3_shocked_steps"][:, sel].astype(int)   # (steps, trials)
        differs = delta != 0
        any_diff = differs.any(axis=0)
        last = np.where(any_diff, n_e3 - 1 - differs[::-1].argmax(axis=0), -1)
        changed += list(any_diff)
        next_round += list(differs[1])
        lost += list(delta.sum(axis=0))
        duration += list(last[any_diff] + 1)
        not_back += list(differs[-1000:].any(axis=0))
        dq += list(d["e3_dq"][sel])
        low += list(d["e3_low"][sel])
        curves.append(delta)
    if not curves:
        out(f"{LABEL[a]:20s}{0:>8d}   no established trials")
        continue
    changed, lost, not_back = np.array(changed), np.array(lost), np.array(not_back)
    impulse[a] = np.concatenate(curves, axis=1).mean(axis=1) / UNITS
    small = f"{np.mean(low):.3f}" if a in ("CoLF", "CK-CoLF") else "-"
    med = f"{np.median(duration):.0f}" if len(duration) else "-"
    mx = f"{np.max(duration):.0f}" if len(duration) else "-"
    out(f"{LABEL[a]:20s}{len(changed):>8d}{changed.mean():>19.3f}{np.mean(next_round):>12.3f}{lost.mean():>17.2f}{np.median(lost):>8.0f}{lost.max():>16d}"
        f"{med:>17s}{mx:>14s}{not_back.mean():>17.3f}{np.mean(dq):>17.4f}{small:>12s}")

fig, ax = plt.subplots(figsize=(6.4, 3.2))
edges = np.unique(np.round(np.logspace(0, np.log10(n_e3), 60)).astype(int))
for a in impulse:
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        xs.append(np.sqrt(lo * hi))
        ys.append(impulse[a][lo - 1:hi - 1].mean())
    ax.plot(xs, ys, color=COLOR[a], ls=STYLE[a], marker=MARKER[a], mfc=COLOR[a] if a in MAIN else "white",
            markevery=6, label=LABEL[a])
ax.set_xscale("log")
ax.set_xlabel("steps after the erroneous observation")
ax.set_ylabel("cooperation lost\n(counterfactual minus shocked)")
ax.set_title("Effect of one erroneous observation on established cooperation", loc="left")
ax.legend(fontsize=7)
save(fig, "fig_e3_single_error")

# ------------------------------------------------------------------------------------------------ mechanism figure
fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True)
for ax, (table, levels, title) in zip(axes, [(mech_e1, E1_LEVELS[1:], "Noise throughout learning (E1)"),
                                             (mech_e2, E2_LEVELS[1:], "Noise on established behaviour (E2, phase B)")]):
    ticks, tick_labels, pos = [], [], 0
    for a in ("CoLF", "CK-CoLF"):
        ax.text(pos + (len(levels) - 1) / 2, 1.14, a, ha="center", va="top", color=INK, fontsize=8)
        for p in levels:
            for k, (color, label) in enumerate([("#6a4ce2", "erroneous observation"), ("#8a8a8a", "correct observation")]):
                m, se = mean_se(table[a, p][:, k])
                ax.bar(pos + (k - 0.5) * 0.36, m, width=0.32, color=color, yerr=se, ecolor=INK2, capsize=1.5,
                       error_kw={"lw": 0.8}, label=label if pos == 0 else None)
            ticks.append(pos)
            tick_labels.append(f"{p:g}")
            pos += 1
        pos += 0.6
    ax.set_xticks(ticks, tick_labels)
    ax.set_xlabel("misperception probability p")
    ax.set_title(title, loc="left")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("share of updates made\nwith the small rate (0.1)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.14))
save(fig, "fig_colf_rate_choice")

(OUT.parent / ("summary.txt" if RESULTS.name == "results" else f"summary_{RESULTS.name}.txt")).write_text(
    "\n".join(lines), encoding="utf-8")
