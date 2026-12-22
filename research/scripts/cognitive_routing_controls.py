#!/usr/bin/env python3
"""Matched frozen circuit interventions, all evaluated through the research CLI."""
import argparse
import copy
import hashlib
import math
import random
import shutil
import subprocess
from pathlib import Path
from mushroom_body_feasibility import ACTION, HIDDEN, ROOT, SEEDS, Runner, make_genome, save


def variants(seed):
    original = make_genome(seed)
    reference = original["grouped"]
    for e in reference["brain"]["edges"]:
        if ACTION <= int(e["post_node_id"]) < ACTION + 28:
            e["plasticity_coefficient"] = 1.0
    arms = {"reference": reference, "direct": original["direct"]}
    for name in ("hidden_off", "one_channel", "permuted", "fast_context", "no_inhibition"):
        arms[name] = copy.deepcopy(reference)
    for n in arms["hidden_off"]["brain"]["hidden_nodes"]:
        n["feedback_receptors"] = [0.0] * 16
    for n in arms["one_channel"]["brain"]["hidden_nodes"][93:]:
        n["feedback_receptors"] = [1.0] + [0.0] * 15
    perm = [i // 2 for i in range(32)]
    random.Random(seed + 93100).shuffle(perm)
    for n, channel in zip(arms["permuted"]["brain"]["hidden_nodes"][93:], perm):
        n["feedback_receptors"] = [float(i == channel) for i in range(16)]
    for n in arms["fast_context"]["brain"]["hidden_nodes"][:28]:
        n["log_time_constant"] = math.log(0.1)
    for e in arms["no_inhibition"]["brain"]["edges"]:
        if int(e["pre_node_id"]) == HIDDEN + 92:
            e["enabled"] = False
    return arms


def provenance(destination):
    save(destination / "provenance.json", dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        cli_sha256=hashlib.sha256((ROOT / "target/release/cli").read_bytes()).hexdigest()))
    (destination / "source.diff").write_bytes(subprocess.check_output(
        ['git', 'diff', '--binary'], cwd=ROOT))
    for p in Path(__file__).parent.glob('*.py'):
        target = destination / "implementation" / p.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(p, target)


def run(destination):
    destination.mkdir(parents=True, exist_ok=False)
    provenance(destination)
    runner = Runner(destination, max_seconds=15, max_work=70_000_000)
    cli = str(ROOT / "target/release/cli")
    options = ["--seed", "93101", "--workers", "1", "--sealed-instances", "2",
               "--sealed-rollouts", "1", "--predictive-coding", "true", "--learning-passes", "16",
               "--action-selection", "greedy", "--generalize", "true", "--snippet-length", "24"]
    runner.call("plan", [cli, "ecology", "next-token", "plan", "--population", "2",
                        "--generations", "1", "--exact-elites", "1",
                        "--training-instances", "1", "--development-instances", "1"] + options, measured=False)
    scores = {}
    for seed in SEEDS:
        scores[str(seed)] = {}
        for name, genome in variants(seed).items():
            path = destination / "genomes" / f"{seed}-{name}.json"
            save(path, genome)
            data = runner.call(f"{seed}-{name}", [cli, "ecology", "next-token", "evaluate", str(path)]
                               + options + ["--per-instance", "true"])
            scores[str(seed)][name] = data["sealed"]["primary"]
            print(seed, name, scores[str(seed)][name]["probe_content_accuracy"], flush=True)
    save(destination / "summary.json", dict(scores=scores, seconds=runner.seconds,
                                           charged_synapse_operations=runner.work))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    run(parser.parse_args().destination.resolve())
