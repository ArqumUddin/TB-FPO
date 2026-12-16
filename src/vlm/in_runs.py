"""A judge that looks, in the method's own runs: an arm names one of the judges in the study's `judges` file in place
of `judge: true`, and its runs ask that one about strips drawn as the benchmark of judges drew them."""

from src.experiments import configs
from src.method.rounds import worst_round
from src.tasks import tasks
from src.vlm import backends, prompts
from src.vlm.vlm import VLMJudge

ARCHIVE = "judge"


def named(arm):
    """The name of the judge that an arm asks, or None for the simulated judge and for none at all."""
    return arm["judge"] if isinstance(arm["judge"], str) else None


def judges(study):
    """The file of judges that the study's arms name, as it is read."""
    return configs.read(study.path.parent / study.config["judges"])


def check(study):
    """Refuses an arm that names a judge that the file does not have, or one that does not look."""
    asked = {arm: named(about) for arm, about in study.config.get("arms", {}).items() if named(about)}
    if not asked:
        return
    if "judges" not in study.config:
        raise ValueError(f"{study.path}: the arm {next(iter(asked))} names a judge, but no file of judges is named "
                         "(`judges`)")
    known = judges(study)["judges"]
    for arm, name in asked.items():
        if name not in known:
            raise ValueError(f"{study.path}: the arm {arm} names the judge {name}, which {study.config['judges']} "
                             f"does not have. It has {', '.join(known)}")
        if known[name]["backend"] == "simulated":
            raise ValueError(f"{study.path}: the arm {arm} names {name}, a simulated judge. That one is `judge: true`, "
                             "with its p in the arm's `changes`")


def described(study, job):
    """All that decides what the judge of a run is shown and asked, for the run's config.yaml. The wish is there only
    if the judge is told one, so that a run made without it is described as it was."""
    found, name = judges(study), named(study.config["arms"][job.learner])
    wish = prompts.wish(found, job.task)
    return {"judge": {"name": name, "settings": found["judges"][name], "system": found["system"],
                      "strip": found["strips"][job.task],
                      "description": " ".join(found["descriptions"][job.task].split()),
                      **({"wish": wish} if wish else {})}}


def made(study, job, folder, tries):
    """What setup.prepare takes for the judge of a run: the judge, with its archive in the run's folder, and the
    settings of the strips that it is shown. A question is sent at most `tries` times."""
    found, name = judges(study), named(study.config["arms"][job.learner])
    settings = found["judges"][name]
    task = prompts.task(found, job.task, tasks.load(job.task, job.level).dt)
    send = backends.backend(settings, found["system"])
    return {"judge": VLMJudge(task, settings["cap"], folder / ARCHIVE, send, tries),
            "strip": found["strips"][job.task]}


def most_calls(run):
    """The most calls that a run may make in all, if every reply needs all its tries: Q, or what the rounds that the
    simulation budget still allows can ask, whichever is less."""
    s, calls = run.settings, run.judge.calls
    left = max(int((s.simulation_budget - run.closing_steps - run.last_steps - run.spent()) // run.round_cost()), 0)
    return max(calls, min(s.Q, calls + left * worst_round(run.standing, s)))


def announce(run, title):
    """Says which model answers and how many calls the run may make, before anything is trained or sent. Stops the run
    if the model cannot be reached, or if that is more than the judge's cap."""
    judge = run.judge
    try:
        facts = judge.send.facts()
    except backends.Unavailable as error:
        raise SystemExit(str(error)) from None
    most = most_calls(run)
    print(f"{title}: the judge is {facts.get('model', 'a model')} through {facts['backend']} {facts['version']}. "
          f"At most {most} calls in all, {judge.calls} of them made before, with "
          f"{judge.tries} {'try' if judge.tries == 1 else 'tries'} per question. Its cap is {judge.cap}", flush=True)
    if most > judge.cap:
        raise SystemExit(f"{title} may need up to {most} calls, more than its cap of {judge.cap}. Nothing was asked")
