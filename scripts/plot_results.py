"""Summarize raw timings and compare serial search with the fastest OpenMP setup."""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from matplotlib import pyplot as plt


STRATEGY_NAMES = {"local": "Thread-local heaps", "shared": "Shared heap"}


def read_timings(paths):
    timings = defaultdict(lambda: defaultdict(list))
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                experiment = tuple(int(row[key]) for key in ("rows", "dimensions", "k", "seed"))
                config = (
                    row["strategy"],
                    row["schedule"],
                    int(row["threads_requested"]),
                    int(row["threads_used"]),
                )
                elapsed = float(row["elapsed_ms"])
                if not math.isfinite(elapsed) or elapsed <= 0 or min(config[2:]) <= 0:
                    raise ValueError(f"{path} contains an invalid timing or thread count")
                timings[experiment][config].append(elapsed)
    return timings


def plot_comparison(axis, experiment, medians, serial):
    parallel = min((config for config in medians if config[0] != "serial"),
                   key=medians.get, default=None)
    if parallel is None:
        raise ValueError(f"Missing OpenMP measurements for rows/dimensions/K/seed {experiment}")

    strategy, schedule, _, threads = parallel
    parallel_time = medians[parallel]
    team = "1 thread used" if threads == 1 else f"{threads} threads used"
    labels = ["Serial search\n1 thread", f"OpenMP parallel search\n{team}"]
    times = [serial, parallel_time]
    bars = axis.barh(labels, times, color=["#42546c", "#13766e"], height=0.52)
    axis.bar_label(bars, labels=[
        f"{time:,.2f} ms" if time >= 1 else f"{time:.3g} ms" for time in times
    ], padding=7, fontsize=12, fontweight="bold")
    axis.invert_yaxis()
    axis.set_xlim(0, max(times) * 1.25)
    axis.margins(y=0.2)
    axis.tick_params(axis="y", length=0, pad=12, labelsize=11)
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.18)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)

    rows, dimensions, k, _ = experiment
    change = parallel_time / serial - 1
    if change < 0:
        outcome = f"OpenMP used {-change:.1%} less search time ({serial / parallel_time:.2f}× speedup)"
    elif change > 0:
        outcome = f"OpenMP used {change:.1%} more search time"
    else:
        outcome = "Both took the same search time"
    axis.set_title(f"{outcome}\n{rows:,} vectors · {dimensions:,} dimensions · K = {k}", pad=14)
    axis.set_xlabel("Median search time (ms) · Shorter bar means faster search\n"
                    f"Best OpenMP configuration · {STRATEGY_NAMES[strategy]} · {schedule} scheduling",
                    labelpad=9)


def plot_experiments(timings, output, title=None, summary=None):
    if not timings:
        raise ValueError("No benchmark timings found")
    figure, axes = plt.subplots(
        len(timings), 1, squeeze=False, figsize=(9.4, 3.8 * len(timings)), layout="constrained"
    )
    figure.suptitle(title or "Serial vs. parallel search", fontsize=17, fontweight="bold")
    writer = csv.writer(sys.stdout if summary is None else summary, lineterminator="\n")
    writer.writerow([
        "rows", "dimensions", "k", "seed", "strategy", "schedule",
        "threads_requested", "threads_used", "trials", "median_ms", "speedup", "efficiency_pct",
    ])
    for (experiment, trials), (axis,) in zip(sorted(timings.items()), axes):
        medians = {config: statistics.median(samples) for config, samples in trials.items()}
        serial = medians.get(("serial", "none", 1, 1))
        if serial is None:
            raise ValueError(f"Missing serial baseline for rows/dimensions/K/seed {experiment}")

        for (strategy, schedule, requested, used), median in sorted(medians.items()):
            config = (strategy, schedule, requested, used)
            ratio = serial / median
            writer.writerow([*experiment, *config, len(trials[config]),
                             f"{median:.6f}", f"{ratio:.3f}", f"{ratio / used * 100:.1f}"])
        plot_comparison(axis, experiment, medians, serial)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title")
    args = parser.parse_args()
    try:
        plot_experiments(read_timings(args.csv), args.output, args.title)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
