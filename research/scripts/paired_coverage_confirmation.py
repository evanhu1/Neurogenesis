#!/usr/bin/env python3
"""Validate demo-prefix semantics, then run the paired coverage confirmation."""
import argparse
import json
import subprocess
import time
from pathlib import Path
from temporal_readout_screen import genome
from cognitive_routing_controls import provenance
from mushroom_body_feasibility import ROOT, Runner, save


def episodes(rows, phase):
    result, current = [], []
    for row in rows:
        if row['phase'] != phase:
            continue
        current.append(row)
        if row['trial_outcome'] is not None:
            result.append(current)
            current = []
    assert not current
    return result


def query_prefixes(rows):
    return [[r['observation'] for r in e if r['expected_action'] is None]
            for e in episodes(rows, 'probe')]


def validate(dest, runner):
    started = time.monotonic()
    cli = str(ROOT / 'target/release/cli')
    traces = {}
    base = [cli, 'ecology', 'symbolic', 'trace', '--seed', '93160', '--ops', 'copy,reve',
            '--bindings', 'scrambled', '--word-len', '2', '--demos', '256', '--queries', '32',
            '--probe-feedback', 'autonomous', '--predictive-coding', 'true']
    for name, prefix in [('4', 4), ('16', 16), ('64', 64), ('256', 256), ('default', None),
                         ('none', 4), ('invalid-zero', 0), ('invalid-large', 257)]:
        args = base + ['--learning-passes', str(512 // (prefix or 256))]
        if prefix is not None:
            args += ['--demo-prefix', str(prefix)]
        if name == 'none':
            args += ['--demonstrations', 'none']
        call = subprocess.run(args, cwd=ROOT, env=runner.env, capture_output=True, text=True, timeout=3)
        path = dest / 'protocol' / name
        save(path / 'command.json', dict(argv=args, returncode=call.returncode))
        (path / 'stdout.jsonl').write_text(call.stdout)
        (path / 'stderr.txt').write_text(call.stderr)
        if name.startswith('invalid'):
            assert call.returncode != 0 and 'demo-prefix' in call.stderr
            continue
        assert call.returncode == 0
        traces[name] = [json.loads(line) for line in call.stdout.splitlines()][1:]
    assert traces['default'] == traces['256']
    query = query_prefixes(traces['256'])
    full_demos = [tuple(r['teaching_target'] for r in e) for e in episodes(traces['256'], 'learning')][:256]
    assert len(set(full_demos)) == 256
    query_words = [tuple(q[-2:]) for q in query]
    demo_words = [tuple(e[5:7]) for e in full_demos]
    assert len(set(query_words)) == 32 and not set(query_words).intersection(demo_words)
    for prefix in (4, 16, 64, 256):
        rows = traces[str(prefix)]
        demos = [tuple(r['teaching_target'] for r in e) for e in episodes(rows, 'learning')]
        assert demos == full_demos[:prefix] * (512 // prefix)
        assert query_prefixes(rows) == query
    assert not episodes(traces['none'], 'learning')
    assert query_prefixes(traces['none']) == query
    elapsed = time.monotonic() - started
    assert elapsed < 3
    save(dest / 'protocol' / 'summary.json', dict(seconds=elapsed, default_exact=True,
        query_prefixes_equal=True, episodes_per_arm=512, disjoint_demo_queries=True,
        invalid_prefixes_rejected=True, none_has_zero_learning=True))


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    path = dest / 'genome.json'
    save(path, genome())
    runner = Runner(dest, max_seconds=25, max_work=300_000_000)
    validate(dest, runner)
    cli = str(ROOT / 'target/release/cli')
    old = ROOT / 'artifacts/research/runs/completed/2026-09-09-coverage-causal-acquisition/correct'
    args = json.loads((old / 'command.json').read_text())['argv']
    args[0] = cli
    args[4] = str(path)
    replay = runner.call('prior-replay', args)
    original = json.loads((old / 'stdout.json').read_text())
    for key in ('sealed', 'per_instance', 'trace', 'agent'):
        assert replay[key] == original[key], key
    options = ['--seed', '93161', '--workers', '1', '--sealed-instances', '8',
               '--sealed-rollouts', '1', '--predictive-coding', 'true', '--action-selection', 'greedy',
               '--word-len', '2', '--queries', '32', '--distinct-words', 'true',
               '--probe-feedback', 'autonomous', '--learn-from-probe-context', 'false',
               '--ops', 'copy,reve', '--bindings', 'scrambled', '--demos', '256']
    results = {}
    for prefix in (4, 16, 64, 256):
        opts = options + ['--demo-prefix', str(prefix), '--learning-passes', str(512 // prefix)]
        runner.call(f'{prefix}-plan', [cli, 'ecology', 'symbolic', 'plan', '--population', '2',
            '--generations', '1', '--exact-elites', '1', '--training-instances', '1',
            '--development-instances', '1'] + opts, measured=False)
        results[str(prefix)] = runner.call(str(prefix), [cli, 'ecology', 'symbolic', 'evaluate',
            str(path)] + opts + ['--per-instance', 'true'])
        print(prefix, results[str(prefix)]['sealed']['primary']['exact_string_rate'], flush=True)
    rates = {n: [i['successful_trials'] / i['completed_trials'] for i in d['per_instance']]
             for n, d in results.items()}
    gate = all(h >= .5 and h - l >= .25 for h, l in zip(rates['256'], rates['4']))
    save(dest / 'summary.json', dict(rates=rates, gate=gate, previous_revision_replay_exact=True,
                                   seconds=runner.seconds, charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    run(p.parse_args().destination.resolve())
