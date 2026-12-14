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
STRATEGY_COLORS = {"serial": "#42546c", "shared": "#a34d24", "local": "#13766e"}
SCHEDULE_ORDER = {"static": 0, "dynamic": 1, "guided": 2}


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


def draw_runtime_bars(axis, labels, times, colors):
    bars = axis.barh(labels, times, color=colors, height=0.52)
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


def describe_experiment(experiment):
    rows, dimensions, k, _ = experiment
    return f"{rows:,} vectors · {dimensions:,} dimensions · K = {k}"


def plot_comparison(axis, experiment, medians, serial):
    parallel = min((config for config in medians if config[0] != "serial"),
                   key=medians.get, default=None)
    if parallel is None:
        raise ValueError(f"Missing OpenMP measurements for rows/dimensions/K/seed {experiment}")

    strategy, schedule, _, threads = parallel
    parallel_time = medians[parallel]
    team = "1 thread used" if threads == 1 else f"{threads} threads used"
    draw_runtime_bars(axis, ["Serial search\n1 thread", f"OpenMP parallel search\n{team}"],
                      [serial, parallel_time], [STRATEGY_COLORS["serial"], STRATEGY_COLORS[strategy]])
    change = parallel_time / serial - 1
    if change < 0:
        outcome = f"OpenMP used {-change:.1%} less search time ({serial / parallel_time:.2f}× speedup)"
    elif change > 0:
        outcome = f"OpenMP used {change:.1%} more search time"
    else:
        outcome = "Both took the same search time"
    axis.set_title(f"{outcome}\n{describe_experiment(experiment)}", pad=14)
    axis.set_xlabel("Median search time (ms) · Shorter bar means faster search\n"
                    f"Best OpenMP configuration · {STRATEGY_NAMES[strategy]} · {schedule} scheduling",
                    labelpad=9)


def plot_schedule_comparison(axis, experiment, medians, serial):
    parallel = sorted(
        (config for config in medians if config[0] in STRATEGY_NAMES),
        key=lambda config: (config[0] != "shared", config[2], SCHEDULE_ORDER[config[1]], config[3]),
    )
    labels, times, colors = ["Serial search · 1 thread"], [serial], [STRATEGY_COLORS["serial"]]
    for config in parallel:
        strategy, schedule, requested, used = config
        team = f"{used} of {requested} threads" if used != requested else (
            "1 thread" if used == 1 else f"{used} threads"
        )
        labels.append(f"{STRATEGY_NAMES[strategy]} · {schedule.title()} · {team}")
        times.append(medians[config])
        colors.append(STRATEGY_COLORS[strategy])
    draw_runtime_bars(axis, labels, times, colors)
    axis.set_title(describe_experiment(experiment), pad=14)
    axis.set_xlabel("Median search time (ms) · Shorter bar means faster search", labelpad=9)


def plot_experiments(timings, output, title=None, summary=None, schedule_output=None):
    if not timings:
        raise ValueError("No benchmark timings found")
    figure, axes = plt.subplots(
        len(timings), 1, squeeze=False, figsize=(9.4, 3.8 * len(timings)), layout="constrained"
    )
    figure.suptitle(title or "Serial vs. parallel search", fontsize=17, fontweight="bold")
    schedule_figure = schedule_axes = None
    if schedule_output is not None:
        height = sum(1.8 + 0.46 * len(trials) for trials in timings.values())
        schedule_figure, schedule_axes = plt.subplots(
            len(timings), 1, squeeze=False, figsize=(10.8, height), layout="constrained"
        )
        schedule_figure.suptitle("Serial and OpenMP by heap and schedule", fontsize=17, fontweight="bold")
    writer = csv.writer(sys.stdout if summary is None else summary, lineterminator="\n")
    writer.writerow([
        "rows", "dimensions", "k", "seed", "strategy", "schedule",
        "threads_requested", "threads_used", "trials", "median_ms", "speedup", "efficiency_pct",
    ])
    for index, (experiment, trials) in enumerate(sorted(timings.items())):
        medians = {config: statistics.median(samples) for config, samples in trials.items()}
        serial = medians.get(("serial", "none", 1, 1))
        if serial is None:
            raise ValueError(f"Missing serial baseline for rows/dimensions/K/seed {experiment}")

        for (strategy, schedule, requested, used), median in sorted(medians.items()):
            config = (strategy, schedule, requested, used)
            ratio = serial / median
            writer.writerow([*experiment, *config, len(trials[config]),
                             f"{median:.6f}", f"{ratio:.3f}", f"{ratio / used * 100:.1f}"])
        plot_comparison(axes[index, 0], experiment, medians, serial)
        if schedule_axes is not None:
            plot_schedule_comparison(schedule_axes[index, 0], experiment, medians, serial)

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)
    if schedule_figure is not None:
        schedule_output.parent.mkdir(parents=True, exist_ok=True)
        schedule_figure.savefig(schedule_output, dpi=150)
        plt.close(schedule_figure)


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
