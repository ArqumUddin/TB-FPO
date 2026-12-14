"""Phase 1: trains both plain learners on every task and rung, writes the report."""

import argparse
import json
from pathlib import Path

from tb_fpo import configs, experiment
from tb_fpo.runlog import REPO


def write_report(path, config, results):
    planned = experiment.jobs(config)
    missing = [j for j in planned if j not in results]
    # Written by hand, and kept apart so that the tables can be made again.
    findings = path.with_name(f"{path.stem}_findings.md")
    lines = ["# Phase 1: the two plain learners", "",
             f"Runs finished: {len(planned) - len(missing)} of {len(planned)}. "
             "Values are mean ± standard deviation over seeds.", "",
             "Convergence is the first evaluation from which return stays within 2% of its final value. "
             "Times include compiling. The best known return of a task is the highest final return of any "
             "run in this report. Held-out starts are drawn from a separate random stream. The push is a "
             "sudden change of body speed that repeats through the episode, and the changed friction is "
             f"{config['evaluation']['friction']} times the normal one.", "",
             *([findings.read_text()] if findings.exists() else []),
             "## Is our FPO++ sound?", "",
             "FPO's ten Playground tasks, zero-sampled, mean ± standard deviation over seeds. With FPO's own number "
             "of simulator steps FPO++ falls short on six of them, so those six were trained again with three times "
             "as many and nothing else changed.", "",
             experiment.learner_check(REPO / "runs", config["learner_check"]), "", "## Benchmark", "",
             experiment.benchmark_tables(experiment.summarize({j: results[j] for j in planned if j in results}))]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", help="train only this one, as JSON")
    parser.add_argument("--learner", help="train only this learner's runs")
    parser.add_argument("--no-train", action="store_true", help="only write the report, from the runs there are")
    args = parser.parse_args()
    config, name = configs.read(args.config), args.config.stem
    directory = REPO / "runs" / name
    if args.job:
        return experiment.run(name, config, experiment.Job(*json.loads(args.job)))
    if not args.no_train:
        experiment.run_missing(__file__, args.config, experiment.jobs(config, args.learner), directory)
    write_report(REPO / "reports" / f"{name}.md", config, experiment.finished(directory))


if __name__ == "__main__":
    main()
