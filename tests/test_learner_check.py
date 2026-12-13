"""The report shows how FPO++ compares with FPO at equal steps and with more of them."""

import json

from tb_fpo import experiment


def write(root, name, task, seed, final):
    d = root / name / f"{task}{seed}"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"task": task, "seed": seed, "final_return": final,
                                               "curve": [{"steps": 60_000_000, "return": final}]}))


def test_the_check_is_reported_at_equal_steps_and_at_more_steps(tmp_path):
    for task, fpo, short, long in (("Easy", 900.0, 900.0, None), ("Slow", 600.0, 300.0, 590.0)):
        write(tmp_path, "fpo", task, 0, fpo)
        for seed in (0, 1):
            write(tmp_path, "short", task, seed, short + 10 * seed)
            if long:
                write(tmp_path, "long", task, seed, long + 10 * seed)
    text = experiment.learner_check(tmp_path, {"fpo": "fpo", "equal": "short", "longer": "long", "published": 759.3})
    assert "| Easy | 900 (1 seed) | 905 ± 7 | not needed |" in text
    assert "| Slow | 600 (1 seed) | 305 ± 7 | 595 ± 7 |" in text
    # A task that was not trained longer keeps its score in the last average.
    assert "| **Average** | 750 | 605 | 750 |" in text
    assert "759.3" in text
