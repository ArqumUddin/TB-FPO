"""Phase 7, prepared only: writes how many calls and images the VLM judge would need. It sends nothing."""

import argparse
from pathlib import Path

import yaml

from tb_fpo import judge_check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="where the estimate is written")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(judge_check.request(yaml.safe_load(args.config.read_text())))
    print(args.out)


if __name__ == "__main__":
    main()
