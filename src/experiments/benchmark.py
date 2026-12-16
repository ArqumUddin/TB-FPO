"""The benchmark that every report has (Section 4 of the instructions), and the GPU memory that a run takes."""

import math
import os
import subprocess
import threading

from src.experiments.tables import show_spread, table, title


def convergence_index(returns, tolerance=0.02):
    """Index of the first evaluation from which return stays near its final value."""
    if not len(returns):
        raise ValueError("no evaluations")
    final = returns[-1]
    band = tolerance * abs(final)
    index = len(returns) - 1
    while index > 0 and abs(returns[index - 1] - final) <= band:
        index -= 1
    return index


class GpuMemory:
    """Peak GPU memory held by this process while the block runs, in MiB."""

    def __init__(self, interval=0.5):
        self.peak = 0
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _sample(self):
        query = ["nvidia-smi", "--query-compute-apps=pid,used_memory",
                 "--format=csv,noheader,nounits"]
        for line in subprocess.check_output(query, text=True).splitlines():
            pid, used = line.split(",")
            if int(pid) == os.getpid():
                self.peak = max(self.peak, int(used))

    def _poll(self):
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self._sample()


def quantities(result):
    """What the benchmark tells of one run."""
    curve = result["curve"]
    final, converged = curve[-1], curve[convergence_index([point["return"] for point in curve])]
    return {"Final return": final["return"], "Time to convergence (s)": converged["seconds"],
            "Iterations to convergence": converged["steps"] / result["steps_per_iteration"],
            "Simulator steps to convergence": converged["steps"], "Return on held-out starts": result["held_out"],
            "Return under a push": result.get("push"), "Return under changed friction": result.get("friction"),
            "Peak GPU memory (MiB)": result["gpu_memory_mib"], "GPU-hours per run": final["seconds"] / 3600,
            "CPU time per run (s)": result["cpu_seconds"]}


FORMS = {"Final return": ",.1f", "Time to convergence (s)": ",.0f", "Iterations to convergence": ",.0f",
         "Simulator steps to convergence": ",.0f", "Return on held-out starts": ",.1f", "Return under a push": ",.1f",
         "Return under changed friction": ",.1f", "Distance from the best": ",.1f", "Peak GPU memory (MiB)": ",.0f",
         "GPU-hours per run": ".3f", "CPU time per run (s)": ",.0f"}


def benchmark_tables(results):
    """A table for every task and level, with one column per learner. The best is the highest final return in it."""
    cells, lines = {}, []
    for job, result in results.items():
        cells.setdefault(job[:2], {}).setdefault(job.learner, []).append(quantities(result))
    for cell, learners in cells.items():
        runs = [run for mine in learners.values() for run in mine]
        best = max((run["Final return"] for run in runs if math.isfinite(run["Final return"])), default=math.nan)
        for run in runs:
            run["Distance from the best"] = best - run["Final return"]
        rows = [[name, *(show_spread([run[name] for run in mine], form) for mine in learners.values())]
                for name, form in FORMS.items()]
        lines += [f"### {title(*cell)}", "",
                  *table(["Quantity", *learners], [["Seeds", *map(len, learners.values())], *rows])]
    return "\n".join(lines)
