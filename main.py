"""TB-FPO: choosing among equally rewarded behaviors with a labeled flow policy. Every command starts here."""

import argparse
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent
CONFIGS = REPO / "configs"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def report(args):
    from src.experiments import reports
    print(reports.write(args.config))


def train(args):
    from src.experiments import configs, experiment
    config, name = configs.read(args.config), args.config.stem
    if args.job:
        return experiment.run(name, config, experiment.Job(*json.loads(args.job)))
    experiment.run_missing(args.config, experiment.jobs(config, args.learner), REPO / "runs" / name)
    report(args)


def census(args):
    from src.experiments import tie_census
    tie_census.train_missing(args.config, args.learner)
    report(args)


def run(args):
    from src.experiments import experiment, reports, trials
    study = trials.read(args.config)
    if args.job:
        return trials.run(study, experiment.Job(*json.loads(args.job)))
    reports.of_study(study)
    failed = trials.run_missing(args.config, study, args.task, args.group)
    report(args)
    if failed:
        raise SystemExit(f"These runs did not get to their end: {'; '.join(map(trials.run_name, failed))}")


def animate(args):
    from src.experiments import animation, configs
    start_seed = configs.read(CONFIGS / "census.yaml")["start_seed"]
    out = args.out or args.run / "animation.mp4"
    frames = animation.film(args.run, out, configs.read(args.config)["strips"], args.seconds, args.fps, start_seed)
    print(f"{out}, {frames} frames")


def journey(args):
    from src.experiments import journey as page
    out = page.write(args.out)
    print(f"{out}, {out.stat().st_size / 1e6:.1f} MB")


def watch(args):
    from src.experiments import colony
    if len(args.run) == 1 and colony.is_run(args.run[0]):
        if not args.out:
            return colony.serve(args.run[0], args.port)
        out = colony.write(args.run[0], args.out)
        return print(f"{out}, {out.stat().st_size / 1e6:.1f} MB")
    for folder in args.run:
        if not folder.is_dir():
            print(f"{folder} is not there yet: its runs are listed once they start")
    if not args.out:
        return colony.serve_study(args.run, args.port)
    out = colony.write_study(args.run, args.out)
    pages = [p for p in out.parent.glob("*.html") if p != out]
    print(f"{out}, {len(pages)} runs, {sum(p.stat().st_size for p in pages) / 1e6:.1f} MB")


def feature_scales(args):
    from src.experiments import feature_scales
    feature_scales.measure_missing(args.config)


def render_tasks(args):
    from src.tasks import render
    render.draw_all(args.out)


def judge_estimate(args):
    from src.experiments import configs
    from src.vlm import judge_check
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(judge_check.request(configs.read(args.config)))
    print(args.out)


def judge_pairs(args):
    from src.experiments import configs
    from src.vlm import pairs
    for task in [args.task] if args.task else configs.read(args.config)["check"]["tasks"]:
        made = pairs.build(args.config, task, args.out / args.config.stem / "pairs" / task, REPO / "runs")
        found = ", ".join(f"{r['found']} of {r['wanted']} from {r['from']:g}" for r in made["ranges"])
        print(f"{task}: {len(made['pairs'])} pairs of {len(made['clips'])} clips, by distance {found}")


def judge_bench(args):
    from src.vlm import bench
    print(bench.run(args.config, args.out, args.judge, args.task, args.most))


def check_learner(args):
    from src.experiments import fpo_tasks
    if args.task:
        return fpo_tasks.run_one(args.config, args.task, args.seed)
    fpo_tasks.run_missing(args.config)


def parse(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(work, text):
        added = commands.add_parser(work.__name__.replace("_", "-"), help=text, description=text)
        added.set_defaults(work=work)
        return added.add_argument

    def config(option, default=None):
        option("--config", type=Path, required=default is None, default=default and CONFIGS / default)

    option = command(train, "Train the plain learners of a config, and write their report.")
    config(option)
    option("--learner", help="only this learner's runs")
    option("--job", help="only this one, as JSON, in this process")
    option = command(census, "Train the seeds that a census lacks, measure every policy, and count the ties.")
    config(option)
    option("--learner", help="train only this learner's runs")
    option = command(run, "Run a config with arms, and write its report. An interrupted run goes on where it stopped.")
    config(option)
    option("--task", help="only this task's runs")
    option("--group", help="only this group of runs, for a config that has groups")
    option("--job", help="only this one, as JSON, in this process")
    config(command(report, "Write the report of any config from the runs there are, without training."))
    option = command(animate, "Make a video of the search of one finished run.")
    option("run", type=Path, help="the folder of the run")
    config(option, "judge_check.yaml")
    option("--out", type=Path, help="animation.mp4 in that folder, unless given")
    option("--seconds", type=float, default=4.0, help="how long every round is shown")
    option("--fps", type=float, default=20.0, help="frames per second, at most one per step")
    option = command(journey, "Write the point mass's story as a page you watch: how the method's labels find both "
                              "routes and are steered to the wanted one, beside where every run of the plain learners "
                              "ended. It works offline.")
    option("--out", type=Path, default=REPO / "runs" / "journey.html")
    option = command(watch, "Watch a run of the method as an ant colony in the browser, live while it trains: the "
                            "labels as ants on a map of what they do, the queen's trust circle and the judge's "
                            "questions. Given study folders, list every run in them on one page that links each "
                            "colony, and pick up new runs as they start. With --out, write the replays as pages that "
                            "work offline.")
    option("run", type=Path, nargs="+", help="the folder of a run, or one or more folders of runs")
    option("--port", type=int, default=8000, help="served at http://127.0.0.1:PORT")
    option("--out", type=Path, help="write this HTML file instead of serving, or for folders of runs a folder of "
                                     "pages with index.html")
    config(command(feature_scales, "Measure what the features are divided by, where that is not stored yet."),
           "feature_scales.yaml")
    option = command(render_tasks, "Draw the start of every task.")
    option("--out", type=Path, default=REPO / "docs" / "images")
    option = command(judge_estimate, "Write how many calls a VLM judge would need. Nothing is sent.")
    config(option, "judge_check.yaml")
    option("--out", type=Path, required=True)
    option = command(judge_pairs, "Choose the pairs of the judge check from finished runs, measure and draw them, and "
                                   "keep them. Every judge is then asked about the same pairs.")
    config(option)
    option("--task", help="only this task")
    option("--out", type=Path, default=REPO / "judge_bench")
    option = command(judge_bench, "Ask a judge about the kept pairs in both orders, going on where it stopped, and "
                                  "write the report of all judges.")
    config(option)
    option("--judge", help="the judge to ask, by its name in the config. Without it, only the report is written")
    option("--task", help="only this task")
    option("--most", type=int, help="ask at most this many questions now")
    option("--out", type=Path, default=REPO / "judge_bench")
    option = command(check_learner, "Train the learner of a config on the ten tasks of FPO's Table 1.")
    config(option)
    option("--task", help="only this one, in this process")
    option("--seed", type=int, default=0, help="for --task")
    return parser.parse_args(arguments)


if __name__ == "__main__":
    args = parse()
    args.work(args)
