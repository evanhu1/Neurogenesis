#!/usr/bin/env python3
"""Compile a small motif hypothesis to ordinary genomes; evaluate via the CLI.

This is not a fly emulation. Biology motivates expansion, inhibition and grouped
plastic readouts; all dynamics/weights/interfaces below are engineering choices.
No task-dependent genome construction, answer decoder, or Python neural simulator.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import tomllib

ROOT = Path(__file__).resolve().parents[2]
MASK = (1 << 64) - 1
HIDDEN = 1 << 63
ACTION = 1 << 62
SEEDS = (7, 27, 47)


def weight(value):
    # Match brain::topology::constrain_weight at birth, including exact zero.
    return math.copysign(max(0.001, min(abs(value), 1.5)), value or 1.0)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def mix(value):
    value ^= value >> 30
    value = value * 0xBF58476D1CE4E5B9 & MASK
    value ^= value >> 27
    value = value * 0x94D049BB133111EB & MASK
    return value ^ (value >> 31)


def innovation(pre, post, previous):
    return mix(mix(mix(0x434F4E4E5F494E4E ^ pre) ^
                       ((post + 0x9E3779B97F4A7C15) & MASK)) ^ int(previous))


def make_genome(seed):
    config = tomllib.loads((ROOT / "config/seed_genome.toml").read_text())
    plasticity = {k: v for k, v in config.items()
                  if k not in ("num_neurons", "num_synapses", "plasticity_maturity_ticks")}
    plasticity.update(initial_learning_rate=0.1, eligibility_retention=0.0,
                      max_weight_delta_per_tick=0.1)
    rng = random.Random(seed)
    nodes, edges = [], []

    def node(index, bias=0.0, tau=0.1, activation="saturating_relu", group=None):
        receptors = [0.0] * 16
        if group is not None:
            receptors[group] = 1.0
        nodes.append(dict(id=str(HIDDEN + index), bias=bias, log_time_constant=math.log(tau),
                          activation_fn=activation, plasticity_receptor=0.0,
                          feedback_receptors=receptors))
        return HIDDEN + index

    def edge(pre, post, weight, plastic=0.0, previous=False):
        edges.append(dict(innovation=str(innovation(pre, post, previous)),
                          pre_node_id=str(pre), post_node_id=str(post),
                          timing="previous_tick" if previous else "current_tick",
                          weight=weight, plasticity_coefficient=plastic, enabled=True))

    context = [node(i, tau=rng.choice((1.0, 2.0, 4.0))) for i in range(28)]
    for i, post in enumerate(context):
        edge(i, post, 1.0)
    expansion = [node(28 + i, bias=-0.15) for i in range(64)]
    for post in expansion:
        for pre in rng.sample(list(range(28)) + context, 6):
            edge(pre, post, 0.8)
    inhibitor = node(92)
    for pre in expansion:
        edge(pre, inhibitor, 1.0 / 64)
        edge(inhibitor, pre, -0.5, previous=True)
    readouts = [node(93 + i, activation="tanh", group=i // 2) for i in range(32)]
    for post in readouts:
        for pre in expansion:
            edge(pre, post, rng.uniform(-0.05, 0.05), plastic=1.0)
    for pre in readouts:
        for a in range(28):
            edge(pre, ACTION + a, rng.uniform(-0.35, 0.35))
    # Independent of decoder weights; no transposition/transport/answer alignment.
    channels = [rng.choice((-0.25, 0.25)) for _ in range(16 * 28)]
    genome = dict(lifecycle={"plasticity_maturity_ticks": config["plasticity_maturity_ticks"]},
                  plasticity=plasticity,
                  brain=dict(hidden_nodes=nodes, action_biases=[0.0] * 28,
                             value_bias=0.0, edges=edges, feedback_channels=channels))
    variants = {"grouped": genome}
    disabled = copy.deepcopy(genome)
    disabled["plasticity"]["initial_learning_rate"] = 0.0
    variants["no_learning"] = disabled
    uninhibited = copy.deepcopy(genome)
    for e in uninhibited["brain"]["edges"]:
        if int(e["pre_node_id"]) == inhibitor:
            e["enabled"] = False
    variants["no_inhibition"] = uninhibited
    direct = copy.deepcopy(genome)
    direct["brain"]["hidden_nodes"] = [n for n in direct["brain"]["hidden_nodes"]
                                           if int(n["id"]) not in readouts]
    direct["brain"]["edges"] = [e for e in direct["brain"]["edges"]
                                   if int(e["pre_node_id"]) not in readouts
                                   and int(e["post_node_id"]) not in readouts]
    direct["brain"]["feedback_channels"] = []
    for pre in expansion:
        for a in range(28):
            direct["brain"]["edges"].append(dict(
                innovation=str(innovation(pre, ACTION + a, False)),
                pre_node_id=str(pre), post_node_id=str(ACTION + a), timing="current_tick",
                weight=0.0, plasticity_coefficient=1.0, enabled=True))
    variants["direct"] = direct
    for name, g in variants.items():
        for e in g["brain"]["edges"]:
            e["weight"] = weight(e["weight"])
        g["brain"]["edges"].sort(key=lambda e: int(e["innovation"]))
        assert len({e["innovation"] for e in g["brain"]["edges"]}) == len(g["brain"]["edges"])
        if name != "direct":
            assert all(e["plasticity_coefficient"] == 0.0 or
                       int(e["post_node_id"]) in readouts for e in g["brain"]["edges"])
    return variants


class Runner:
    def __init__(self, destination, max_seconds=60, max_work=100_000_000):
        self.destination = destination
        self.seconds = 0.0
        self.work = 0
        self.records = []
        self.max_seconds = max_seconds
        self.max_work = max_work
        self.env = dict(os.environ, RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1")

    def call(self, label, argv, measured=True):
        if self.seconds >= self.max_seconds or self.work >= self.max_work:
            raise RuntimeError("registered evaluation budget exhausted")
        path = self.destination / label
        path.mkdir(parents=True, exist_ok=True)
        save(path / "command.json", dict(argv=argv, env_overrides={
            k: self.env[k] for k in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}))
        started = time.monotonic()
        with (path / "stdout.json").open("w") as out, (path / "stderr.txt").open("w") as err:
            subprocess.run(argv, cwd=ROOT, env=self.env, stdout=out, stderr=err,
                           timeout=min(10, self.max_seconds - self.seconds), check=True)
        elapsed = time.monotonic() - started
        self.seconds += elapsed
        data = json.loads((path / "stdout.json").read_text())
        primary = data.get("sealed", {}).get("primary", {})
        # --per-instance and --trace-instance repeat evaluations; charge all work.
        instances = data.get("per_instance")
        if measured and instances is None:
            raise RuntimeError("per-instance counters required for resource accounting")
        work = 2 * sum(x["brain_synapse_operations"] for x in (instances or []))
        if data.get("trace_instance") is not None:
            # This study explicitly uses one rollout per instance.
            work += instances[data["trace_instance"]]["brain_synapse_operations"]
        self.work += work
        self.records.append(dict(label=label, seconds=elapsed, charged_synapse_operations=work,
                                 metrics=primary if measured else None))
        save(self.destination / "execution.json", dict(seconds=self.seconds,
             charged_synapse_operations=self.work, records=self.records))
        return data


def run(destination):
    if (destination / "execution.json").exists():
        raise RuntimeError("use a new destination; do not overwrite inspected results")
    destination.mkdir(parents=True, exist_ok=True)
    cli = str(ROOT / "target/release/cli")
    save(destination / "provenance.json", dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        cli_sha256=hashlib.sha256(Path(cli).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        canonical_seed_sha256=hashlib.sha256((ROOT / "config/seed_genome.toml").read_bytes()).hexdigest(),
        construction_seeds=SEEDS, schema=15))
    for seed in SEEDS:
        for name, genome in make_genome(seed).items():
            save(destination / "genomes" / f"{seed}-{name}.json", genome)
    runner = Runner(destination)

    def evaluate(seed, variant, passes, panel, extra=(), task="next-token"):
        genome = str(destination / "genomes" / f"{seed}-{variant}.json")
        argv = [cli, "ecology", task, "evaluate", genome, "--seed", str(panel),
                "--workers", "1", "--sealed-instances", "4", "--sealed-rollouts", "1",
                "--predictive-coding", "true", "--learning-passes", str(passes),
                "--action-selection", "greedy", "--per-instance", "true"]
        if task == "next-token":
            argv += ["--generalize", "true", "--snippet-length", "24"]
        else:
            argv += ["--word-len", "2", "--demos", "4", "--queries", "4",
                     "--distinct-words", "true", "--probe-feedback", "autonomous",
                     "--learn-from-probe-context", "true"]
        return argv + list(extra)

    plan = [cli, "ecology", "next-token", "plan", "--population", "2", "--generations", "1",
            "--exact-elites", "1", "--workers", "1", "--generalize", "true",
            "--snippet-length", "24", "--predictive-coding", "true", "--learning-passes", "16",
            "--training-instances", "1", "--development-instances", "1", "--sealed-instances", "4"]
    runner.call("plan", plan, measured=False)
    # Cheap actual execution integrity before the dose study.
    trace_args = evaluate(7, "grouped", 1, 93010, ("--trace-instance", "0"))
    first = runner.call("integrity-first", trace_args, measured=False)
    second = runner.call("integrity-replay", trace_args, measured=False)
    assert first == second, "frozen replay differs"
    assert json.dumps(first, allow_nan=False)
    assert all(i["nonzero_action_edge_update_count"] == 0 for i in first["per_instance"])
    disabled = runner.call("integrity-disabled", evaluate(7, "no_learning", 1, 93010), measured=False)
    assert all(i["nonzero_internal_edge_update_count"] == 0 and
               i["nonzero_action_edge_update_count"] == 0 for i in disabled["per_instance"])
    probe_rows = [row for row in first["trace"] if row["phase"] == "probe"]
    assert probe_rows and all(not row["learned"] for row in probe_rows)
    save(destination / "integrity.json", dict(replay_exact=True,
         trace_fields=sorted(first["trace"][0]),
         note="Trace actions/logits are real CLI execution. Hidden activity sparsity is not measured."))
    scores = {}
    for seed in SEEDS:
        for variant in ("grouped", "no_learning", "no_inhibition", "direct"):
            for passes in (1, 4, 16):
                label = f"discovery/{seed}-{variant}-p{passes}"
                data = runner.call(label, evaluate(seed, variant, passes, 93011))
                scores[seed, variant, passes] = data["sealed"]["primary"]
                if variant == "no_learning":
                    assert all(i["nonzero_internal_edge_update_count"] == 0 and
                               i["nonzero_action_edge_update_count"] == 0 for i in data["per_instance"])
                print(label, data["sealed"]["primary"].get("probe_content_accuracy"), flush=True)
    content = lambda s, v, p: scores[s, v, p]["probe_content_accuracy"]
    gains = {str(s): dict(dose=content(s, "grouped", 16) - content(s, "grouped", 1),
                         learning=content(s, "grouped", 16) - content(s, "no_learning", 16),
                         direct_dose=content(s, "direct", 16) - content(s, "direct", 1)) for s in SEEDS}
    grouped_pass = all(g["dose"] >= 0.1 and g["learning"] >= 0.1 for g in gains.values())
    # The comparator gate is only dose improvement; no disabled comparator arm
    # was registered, so this cannot establish its no-learning causal effect.
    direct_pass = all(g["direct_dose"] >= 0.1 for g in gains.values())
    summary = dict(gains=gains, grouped_discovery_gate=grouped_pass,
                   direct_dose_gate=direct_pass, confirmation_complete=False,
                   symbolic_screen_complete=False)
    save(destination / "summary.json", summary)
    if grouped_pass:
        confirmation = {}
        for seed in SEEDS:
            for variant, passes in (("grouped", 1), ("grouped", 16), ("no_learning", 16)):
                data = runner.call(f"confirmation/{seed}-{variant}-p{passes}",
                                   evaluate(seed, variant, passes, 93012))
                confirmation[seed, variant, passes] = data["sealed"]["primary"]["probe_content_accuracy"]
        summary["confirmation_complete"] = True
        summary["confirmation_gate"] = all(
            confirmation[s, "grouped", 16] - confirmation[s, v, p] >= 0.1
            for s in SEEDS for v, p in (("grouped", 1), ("no_learning", 16)))
    if grouped_pass or direct_pass:
        variant = "grouped" if grouped_pass else "direct"
        for seed in SEEDS:
            for operation in ("copy", "reve"):
                for demos in ("correct", "none", "misleading"):
                    runner.call(f"symbolic/{seed}-{variant}-{operation}-{demos}",
                                evaluate(seed, variant, 8, 93013,
                                         ("--ops", operation, "--demonstrations", demos), "symbolic"))
        summary["symbolic_screen_complete"] = True
    summary.update(evaluation_seconds=runner.seconds, charged_synapse_operations=runner.work)
    save(destination / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.destination.resolve())
