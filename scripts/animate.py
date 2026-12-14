"""Makes a video of the search of one finished run, round by round up to the stopping point."""

import argparse
from pathlib import Path

import yaml

from tb_fpo import animation
from tb_fpo.runlog import REPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="the folder of the run, like runs/phase_6/seed0-...")
    parser.add_argument("--out", type=Path, help="animation.mp4 in that folder, unless given")
    parser.add_argument("--seconds", type=float, default=4.0, help="how long every round is shown")
    parser.add_argument("--fps", type=float, default=20.0, help="frames per second, at most one per step")
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "judge_check.yaml", help="has the cameras")
    args = parser.parse_args()
    # The start state from which the census looks at every policy too.
    start_seed = yaml.safe_load((REPO / "configs" / "census.yaml").read_text())["start_seed"]
    out = args.out or args.run / "animation.mp4"
    frames = animation.film(args.run, out, yaml.safe_load(args.config.read_text())["strips"], args.seconds, args.fps,
                            start_seed)
    print(f"{out}, {frames} frames")


if __name__ == "__main__":
    main()
