#!/usr/bin/env python3
"""Audit an explicitly defined candidate core in published male CNS tables.

Requires pyarrow==19.0.1. Input checksums and URLs are supplied by the acquisition
manifest. Edges are synapse counts between cross-matched types, not physiological
weights or individual-neuron connections. No inferred signs or learning rules.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.feather as feather

pa.set_cpu_count(1)
pa.set_io_thread_count(1)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def role(row):
    if row["class"] == "Kenyon_Cell":
        return "KC"
    if row["class"] == "MBON":
        return "MBON"
    if row["type"] == "APL":
        return "APL"
    if row["class"] == "DAN" and (row["type"] or "").startswith(("PAM", "PPL")):
        return "candidate_DAN"
    return None


def extract(source, destination):
    started = time.monotonic()
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source / "manifest.json").read_text())
    for name in ("annotations.feather", "mappings.json", "edges.feather"):
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == manifest[name]["sha256"]
    rows = feather.read_table(source / "annotations.feather", use_threads=False,
                              columns=["bodyId", "type", "class", "somaSide", "superclass"]).to_pylist()
    mapping = json.loads((source / "mappings.json").read_text())
    core = [dict(row, role=role(row), graph_label=mapping.get(str(row["bodyId"])))
            for row in rows if role(row)]
    members, all_members = defaultdict(list), defaultdict(list)
    for row in core:
        if row["graph_label"]:
            members[row["graph_label"]].append(row)
    for row in rows:
        if str(row["bodyId"]) in mapping:
            all_members[mapping[str(row["bodyId"])]].append(row)
    mixed_labels = {label: len(all_members[label]) - len(group)
                    for label, group in members.items() if len(all_members[label]) != len(group)}
    # Do not silently import non-core neurons bundled into a cross-matched label.
    assert not mixed_labels, f"mixed membership needs manual boundary decision: {mixed_labels}"
    labels = set(members)
    mbons = {k for k, v in members.items() if any(r["role"] == "MBON" for r in v)}
    dans = {k for k, v in members.items() if any(r["role"] == "candidate_DAN" for r in v)}
    category_counts, category_synapses = Counter(), Counter()
    role_edges = Counter()
    incoming, outgoing = Counter(), Counter()
    from_mbon, to_dan = Counter(), Counter()
    direct_core_to_dan = Counter()
    core_edges = []
    total_male_edges = 0
    data = feather.read_table(source / "edges.feather", use_threads=False,
                              columns=["pre", "post", "weight_m"])
    with (destination / "boundary-edges.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pre", "post", "male_synapses", "direction"])
        for batch in data.to_batches(max_chunksize=32768):
            pre, post, weights = [column.to_pylist() for column in batch.columns]
            for a, b, w in zip(pre, post, weights):
                assert w >= 0 and w == int(w), "unexpected scaled/non-integral synapse counts"
                if w == 0:
                    continue
                total_male_edges += 1
                w = int(w)
                a_in, b_in = a in labels, b in labels
                if a_in and b_in:
                    category = "internal"
                    core_edges.append(dict(pre=a, post=b, male_synapses=w))
                    ra = sorted({r["role"] for r in members[a]})
                    rb = sorted({r["role"] for r in members[b]})
                    role_edges[f'{"+".join(ra)} -> {"+".join(rb)}'] += w
                    if b in dans and any(r["role"] == "KC" for r in members[a]):
                        direct_core_to_dan[b] += w
                elif a_in:
                    category = "outgoing"
                    outgoing[b] += w
                    writer.writerow([a, b, w, category])
                elif b_in:
                    category = "incoming"
                    incoming[a] += w
                    writer.writerow([a, b, w, category])
                else:
                    continue
                category_counts[category] += 1
                category_synapses[category] += w
                if a in mbons and b not in labels:
                    from_mbon[b] += w
                if b in dans and a not in labels:
                    to_dan[a] += w
    feedback = [dict(label=k, from_MBON_synapses=from_mbon[k],
                     to_candidate_DAN_synapses=to_dan[k],
                     annotations=all_members.get(k, []))
                for k in from_mbon.keys() & to_dan.keys()
                if from_mbon[k] >= 10 and to_dan[k] >= 10]
    feedback.sort(key=lambda r: (-min(r["from_MBON_synapses"], r["to_candidate_DAN_synapses"]), r["label"]))
    save(destination / "candidate-core.json", dict(
        representation="cross-matched central-brain cell-type graph, both hemispheres aggregated",
        neurons=core, edges=core_edges, source_manifest=manifest))
    save(destination / "feedback-boundary-candidates.json", feedback)
    save(destination / "boundary-rankings.json", dict(
        incoming=incoming.most_common(), outgoing=outgoing.most_common()))
    incoming_total = category_synapses["internal"] + category_synapses["incoming"]
    outgoing_total = category_synapses["internal"] + category_synapses["outgoing"]
    summary = dict(
        candidate_neurons=len(core), neurons_by_role=dict(Counter(r["role"] for r in core)),
        neurons_by_side=dict(Counter(r["somaSide"] for r in core)),
        mapped_candidate_neurons=sum(len(x) for x in members.values()),
        missing_mapping=[r for r in core if not r["graph_label"]],
        candidate_type_groups=len(labels), male_positive_edges_in_source=total_male_edges,
        edge_counts=dict(category_counts), synapse_counts=dict(category_synapses),
        incoming_boundary_fraction=category_synapses["incoming"] / incoming_total,
        outgoing_boundary_fraction=category_synapses["outgoing"] / outgoing_total,
        role_to_role_synapse_counts=dict(sorted(role_edges.items())),
        candidate_DAN_groups_with_KC_input=len(direct_core_to_dan),
        candidate_DAN_groups_without_KC_input=sorted(dans - direct_core_to_dan.keys()),
        two_hop_feedback_boundary_candidates=len(feedback),
        elapsed_seconds=time.monotonic()-started,
        limitations=["Cell-type aggregate, not individual synapses/neurons in the simulator",
                     "Candidate PAM/PPL population is not a verified compartment inventory",
                     "Boundary ratios cover only edges in the authors' central-brain comparison table",
                     "No neurotransmitter signs, receptor effects, dynamics or plasticity inferred",
                     "Unmapped neurons excluded from graph statistics; inspect missing_mapping"])
    save(destination / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract(args.source, args.destination)
