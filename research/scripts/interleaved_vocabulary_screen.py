#!/usr/bin/env python3
"""Interleaved protocol checks and a small generic nonlinear learner screen."""
import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path
from temporal_readout_screen import genome
from paired_coverage_confirmation import episodes, query_prefixes
from cognitive_routing_controls import provenance
from mushroom_body_feasibility import ROOT, HIDDEN, ACTION, SEEDS, Runner, innovation, save, weight


def nonlinear(seed):
    g = genome(6)
    g['plasticity'].update(initial_learning_rate=.01, max_weight_delta_per_tick=.01)
    b = g['brain']
    b['edges'] = [e for e in b['edges'] if int(e['post_node_id']) >= HIDDEN]
    rng = random.Random(seed)
    for j in range(64):
        node = HIDDEN + 168 + j
        b['hidden_nodes'].append(dict(id=str(node), bias=0., log_time_constant=math.log(.1),
            activation_fn='tanh', plasticity_receptor=0.,
            feedback_receptors=[float(k == j // 4) for k in range(16)]))
        for pre in range(HIDDEN, HIDDEN + 168):
            b['edges'].append(dict(innovation=str(innovation(pre, node, False)),
                pre_node_id=str(pre), post_node_id=str(node), timing='current_tick',
                weight=weight(rng.uniform(-.05, .05)), plasticity_coefficient=1., enabled=True))
        for a in range(28):
            post = ACTION + a
            b['edges'].append(dict(innovation=str(innovation(node, post, False)),
                pre_node_id=str(node), post_node_id=str(post), timing='current_tick',
                weight=weight(rng.uniform(-.05, .05)), plasticity_coefficient=1., enabled=True))
    b['feedback_channels'] = [rng.choice((-.25, .25)) for _ in range(16 * 28)]
    b['edges'].sort(key=lambda e: int(e['innovation']))
    return g


def validate(dest, runner, cli):
    started = time.monotonic()
    traces = {}
    base = [cli, 'ecology', 'symbolic', 'trace', '--seed', '93200', '--ops', 'copy,reve',
            '--bindings', 'scrambled', '--interleaved-operations', 'true', '--word-len', '2',
            '--demos', '256', '--queries', '32', '--learning-passes', '1']
    for name, extra in [('correct', []), ('none', ['--demonstrations', 'none']),
                       ('misleading', ['--demonstrations', 'misleading']),
                       ('opposite', ['--demonstrations', 'misleading', '--score-binding', 'opposite']),
                       ('prefix', ['--demo-prefix', '2'])]:
        args = base + extra
        call = subprocess.run(args, cwd=ROOT, env=runner.env, capture_output=True, text=True, timeout=3)
        path = dest / 'protocol' / name
        save(path / 'command.json', dict(argv=args, returncode=call.returncode))
        (path / 'stdout.jsonl').write_text(call.stdout)
        (path / 'stderr.txt').write_text(call.stderr)
        assert call.returncode == 0
        traces[name] = [json.loads(line) for line in call.stdout.splitlines()][1:]
    query = query_prefixes(traces['correct'])
    assert all(query_prefixes(rows) == query for rows in traces.values())
    assert not episodes(traces['none'], 'learning')
    full = episodes(traces['correct'], 'learning')
    misleading = episodes(traces['misleading'], 'learning')
    meanings = {}
    seen_words = set()
    for index, (a, b) in enumerate(zip(full, misleading)):
        sa = [r['teaching_target'] for r in a]
        sb = [r['teaching_target'] for r in b]
        assert sa[:8] == sb[:8] and sa[8:10] == sb[8:10][::-1]
        name = ''.join(sa[:4])
        source = tuple(sa[5:7])
        target = tuple(sa[8:10])
        seen_words.add(source)
        if index < 2:
            assert source != source[::-1]
        if source != source[::-1]:
            operation = 'copy' if source == target else 'reve'
            assert target in (source, source[::-1])
            assert meanings.setdefault(name, operation) == operation
    assert set(meanings) == {'copy', 'reve'} and set(meanings.values()) == {'copy', 'reve'}
    assert len(seen_words) == 256
    assert {''.join(q[1:5]) for q in query} == {'copy', 'reve'}
    assert not seen_words.intersection(tuple(q[-2:]) for q in query)
    assert [[r['teaching_target'] for r in e] for e in episodes(traces['prefix'], 'learning')] == [
        [r['teaching_target'] for r in e] for e in full[:2]]
    # Evaluator-only opposite scoring must preserve emitted context and fixed actions.
    for a, b in zip(traces['misleading'], traces['opposite']):
        assert all(a[k] == b[k] for k in ('phase', 'observation', 'action', 'teaching_target'))
    elapsed = time.monotonic() - started
    assert elapsed < 3
    save(dest / 'protocol' / 'summary.json', dict(seconds=elapsed, stable_meanings=meanings,
         both_query_names=True, paired_words_and_names=True, demo_query_disjoint=True))


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    runner = Runner(dest, max_seconds=30, max_work=800_000_000)
    cli = str(ROOT / 'target/release/cli')
    validate(dest, runner, cli)
    direct = genome(6)
    direct['plasticity'].update(initial_learning_rate=.01, max_weight_delta_per_tick=.01)
    arms = {'direct': direct, **{f'nonlinear-{seed}': nonlinear(seed) for seed in SEEDS}}
    for name, g in arms.items():
        save(dest / 'genomes' / f'{name}.json', g)
    # Recheck the unchanged single-operation contract after adding the new option.
    old = ROOT / 'artifacts/research/runs/completed/2026-09-09-coverage-causal-acquisition/correct'
    args = json.loads((old / 'command.json').read_text())['argv']
    replay_path = dest / 'genomes' / 'prior-four.json'
    save(replay_path, genome())
    args[0], args[4] = cli, str(replay_path)
    replay = runner.call('prior-replay', args)
    original = json.loads((old / 'stdout.json').read_text())
    for key in ('sealed', 'per_instance', 'trace', 'agent'):
        assert replay[key] == original[key], key
    options = ['--seed', '93201', '--workers', '1', '--sealed-instances', '4',
        '--sealed-rollouts', '1', '--predictive-coding', 'true', '--action-selection', 'greedy',
        '--word-len', '2', '--queries', '32', '--distinct-words', 'true',
        '--probe-feedback', 'autonomous', '--learn-from-probe-context', 'false',
        '--ops', 'copy,reve', '--bindings', 'scrambled', '--interleaved-operations', 'true',
        '--demos', '256', '--learning-passes', '2']
    runner.call('plan', [cli, 'ecology', 'symbolic', 'plan', '--population', '2', '--generations', '1',
        '--exact-elites', '1', '--training-instances', '1', '--development-instances', '1'] + options,
        measured=False)
    results = {}
    for name in arms:
        path = dest / 'genomes' / f'{name}.json'
        data = runner.call(name, [cli, 'ecology', 'symbolic', 'evaluate', str(path)] +
                           options + ['--per-instance', 'true'])
        results[name] = dict(primary=data['sealed']['primary'], per_instance=data['per_instance'])
        print(name, data['sealed']['primary']['exact_string_rate'], flush=True)
    save(dest / 'summary.json', dict(results=results, previous_revision_replay_exact=True,
        seconds=runner.seconds, charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    run(p.parse_args().destination.resolve())
