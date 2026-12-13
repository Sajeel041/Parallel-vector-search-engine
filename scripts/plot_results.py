"""Summarize raw benchmark timings and plot median time and speedup."""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from matplotlib import pyplot as plt


COLORS = {"serial": "0.4", "local": "#176b6f", "shared": "#a34d24"}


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


def plot_single_team(runtime, speedup, medians, serial):
    ordered = sorted(medians, key=lambda config: (config[0] != "serial", config))
    labels = [
        "Serial" if strategy == "serial" else f"{strategy.capitalize()}, {schedule} ({used} threads)"
        for strategy, schedule, _, used in ordered
    ]
    times = [medians[config] for config in ordered]
    colors = [COLORS[config[0]] for config in ordered]
    runtime.barh(labels, times, color=colors)
    speedup.barh(labels, [serial / time for time in times], color=colors)
    runtime.invert_yaxis()
    speedup.invert_yaxis()
    speedup.tick_params(axis="y", labelleft=False, left=False)
    runtime.set_xlabel("Median search time (ms)")
    speedup.set_xlabel("Speedup vs. serial (×)")
    speedup.axvline(1, color="0.65", linestyle=":")
    runtime.grid(axis="x", alpha=0.25)
    speedup.grid(axis="x", alpha=0.25)


def plot_experiments(timings, output, title=None, summary=None):
    if not timings:
        raise ValueError("No benchmark timings found")
    figure, axes = plt.subplots(
        len(timings), 2, squeeze=False, figsize=(11, 3.4 * len(timings)), layout="constrained"
    )
    if title:
        figure.suptitle(title)
    writer = csv.writer(sys.stdout if summary is None else summary, lineterminator="\n")
    writer.writerow([
        "rows", "dimensions", "k", "seed", "strategy", "schedule",
        "threads_requested", "threads_used", "trials", "median_ms", "speedup", "efficiency_pct",
    ])
    for (experiment, trials), (runtime, speedup) in zip(sorted(timings.items()), axes):
        medians = {config: statistics.median(samples) for config, samples in trials.items()}
        serial = medians.get(("serial", "none", 1, 1))
        if serial is None:
            raise ValueError(f"Missing serial baseline for rows/dimensions/K/seed {experiment}")

        series = defaultdict(list)
        for (strategy, schedule, requested, used), median in sorted(medians.items()):
            config = (strategy, schedule, requested, used)
            ratio = serial / median
            writer.writerow([*experiment, *config, len(trials[config]),
                             f"{median:.6f}", f"{ratio:.3f}", f"{ratio / used * 100:.1f}"])
            if strategy != "serial":
                series[strategy, schedule].append((requested, used, median, ratio))

        rows, dimensions, k, seed = experiment
        configuration = f"{rows:,} rows · {dimensions:,} dimensions · K = {k}"
        if seed:
            configuration += f" · seed {seed}"
        runtime.set_title(configuration)
        ticks = sorted({point[0] for points in series.values() for point in points})
        if len(ticks) == 1:
            plot_single_team(runtime, speedup, medians, serial)
            continue

        runtime.axhline(serial, color=COLORS["serial"], linestyle=":", label="Serial")
        speedup.axhline(1, color=COLORS["serial"], linestyle=":")
        for (strategy, schedule), points in sorted(series.items()):
            requested, used, medians_ms, ratios = zip(*points)
            style = "-" if schedule == "static" else "--"
            label = f"{strategy.capitalize()}, {schedule}"
            runtime.plot(requested, medians_ms, style, marker="o", color=COLORS[strategy], label=label)
            speedup.plot(requested, ratios, style, marker="o", color=COLORS[strategy])
            for x, actual, ratio in zip(requested, used, ratios):
                if x != actual:
                    speedup.annotate(f"{actual} used", (x, ratio), xytext=(3, 5),
                                     textcoords="offset points", fontsize=8)

        runtime.set_ylabel("Median search time (ms)")
        speedup.set_ylabel("Speedup vs. serial (×)")
        runtime.legend(fontsize=8)
        for axis in (runtime, speedup):
            axis.set_xlabel("Requested OpenMP threads")
            axis.set_xticks(ticks)
            axis.grid(axis="y", alpha=0.25)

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
