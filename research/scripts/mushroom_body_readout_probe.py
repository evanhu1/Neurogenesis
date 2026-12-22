#!/usr/bin/env python3
"""Frozen local-readout adaptation control; see preregistered research record."""
import argparse
import copy
import hashlib
from pathlib import Path
import subprocess

from mushroom_body_feasibility import ACTION, ROOT, SEEDS, Runner, make_genome, save


def run(destination, panel_seed=93021, instances=2, paired_only=False):
    if (destination / "execution.json").exists():
        raise RuntimeError("use a new destination")
    destination.mkdir(parents=True, exist_ok=True)
    cli = str(ROOT / "target/release/cli")
    runner = Runner(destination, max_seconds=15, max_work=40_000_000)
    save(destination / "provenance.json", dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        cli_sha256=hashlib.sha256(Path(cli).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        compiler_sha256=hashlib.sha256((Path(__file__).parent / "mushroom_body_feasibility.py").read_bytes()).hexdigest(),
        panel_seed=panel_seed, instances=instances, paired_only=paired_only))
    common = ["--seed", str(panel_seed), "--workers", "1", "--sealed-instances", str(instances),
              "--sealed-rollouts", "1", "--predictive-coding", "true", "--learning-passes", "16",
              "--action-selection", "greedy", "--generalize", "true", "--snippet-length", "24"]
    runner.call("plan", [cli, "ecology", "next-token", "plan", "--population", "2",
                        "--generations", "1", "--exact-elites", "1",
                        "--training-instances", "1", "--development-instances", "1"] + common, measured=False)
    scores = {}
    for seed in SEEDS:
        original = make_genome(seed)
        adaptive = copy.deepcopy(original["grouped"])
        for edge in adaptive["brain"]["edges"]:
            if ACTION <= int(edge["post_node_id"]) < ACTION + 28:
                edge["plasticity_coefficient"] = 1.0
        hidden_off = copy.deepcopy(adaptive)
        for node in hidden_off["brain"]["hidden_nodes"]:
            node["feedback_receptors"] = [0.0] * 16
        no_learning = copy.deepcopy(adaptive)
        no_learning["plasticity"]["initial_learning_rate"] = 0.0
        direct_off = copy.deepcopy(original["direct"])
        direct_off["plasticity"]["initial_learning_rate"] = 0.0
        arms = {"adaptive": adaptive, "hidden_off": hidden_off, "no_learning": no_learning,
                "direct": original["direct"], "direct_off": direct_off}
        if paired_only:
            arms = {k: v for k, v in arms.items() if k in ("adaptive", "hidden_off")}
        for name, genome in arms.items():
            path = destination / "genomes" / f"{seed}-{name}.json"
            save(path, genome)
            data = runner.call(f"{seed}-{name}", [cli, "ecology", "next-token", "evaluate", str(path)]
                               + common + ["--per-instance", "true"])
            if name in ("hidden_off", "no_learning", "direct", "direct_off"):
                assert all(i["nonzero_internal_edge_update_count"] == 0 for i in data["per_instance"])
            if name in ("no_learning", "direct_off"):
                assert all(i["nonzero_action_edge_update_count"] == 0 for i in data["per_instance"])
            scores[seed, name] = data["sealed"]["primary"]["probe_content_accuracy"]
            print(seed, name, scores[seed, name], flush=True)
    gains = {str(s): dict(hidden=scores[s, "adaptive"] - scores[s, "hidden_off"]) for s in SEEDS}
    if not paired_only:
        for s in SEEDS:
            gains[str(s)].update(adaptive_learning=scores[s, "adaptive"] - scores[s, "no_learning"],
                                 output_learning=scores[s, "hidden_off"] - scores[s, "no_learning"],
                                 direct_learning=scores[s, "direct"] - scores[s, "direct_off"])
    save(destination / "summary.json", dict(gains=gains,
         hidden_learning_gate=all(x["hidden"] >= 0.1 for x in gains.values()),
         output_learning_gate=None if paired_only else all(x["output_learning"] >= 0.1 for x in gains.values()),
         direct_learning_gate=None if paired_only else all(x["direct_learning"] >= 0.1 for x in gains.values()),
         seconds=runner.seconds, charged_synapse_operations=runner.work))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--panel-seed", type=int, default=93021)
    parser.add_argument("--instances", type=int, default=2)
    parser.add_argument("--paired-only", action="store_true")
    args = parser.parse_args()
    run(args.destination.resolve(), args.panel_seed, args.instances, args.paired_only)
