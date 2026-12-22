#!/usr/bin/env python3
"""Reanalyze saved CLI results for the coverage paper; never run a brain.

Run from any directory. Optional --plot requires matplotlib. Bootstrap units are
whole lifetimes; intervals describe these small panels, not evolutionary seeds.
"""
import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'artifacts/research/runs'
STUDIES = [
    'demonstration-coverage-curve', 'coverage-causal-acquisition',
    'paired-coverage-confirmation', 'coverage-architecture-controls',
    'history-length-transfer', 'bounded-readout-confidence',
    'interleaved-vocabulary-screen', 'context-gated-readout',
]


def study(name):
    slug = '2026-09-09-' + name
    paths = [RUNS / state / slug for state in ('completed', 'active')]
    present = [p for p in paths if p.exists()]
    assert len(present) == 1, (name, present)
    return present[0]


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


def interval(values):
    rng = random.Random(93231)
    draws = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                   for _ in range(10000))
    return {'mean': sum(values) / len(values), 'percentile_95': [draws[249], draws[9749]],
            'unit': 'lifetime', 'resamples': 10000, 'seed': 93231}


def run(destination, plot):
    destination.mkdir(parents=True, exist_ok=True)
    sources = {}

    def read(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    rows, costs = [], []
    for name in STUDIES:
        base = study(name)
        for path in sorted(base.rglob('stdout.json')):
            data = read(path)
            if not isinstance(data, dict) or not data.get('per_instance'):
                continue
            arm = str(path.parent.relative_to(base))
            primary = data['sealed']['primary']
            assert sum(i['successful_trials'] for i in data['per_instance']) == primary['successful_trials']
            assert sum(i['completed_trials'] for i in data['per_instance']) == primary['completed_trials']
            for i, item in enumerate(data['per_instance']):
                rows.append(dict(study=name, arm=arm, lifetime=i,
                    exact=item['successful_trials'], queries=item['completed_trials'],
                    content_correct=item['probe_content_correct'], content_ticks=item['probe_content_ticks'],
                    end_correct=item['probe_end_correct'], end_ticks=item['probe_end_ticks']))
        for path in sorted(base.rglob('execution.json')):
            data = read(path)
            assert sum(x['charged_synapse_operations'] for x in data['records']) == data['charged_synapse_operations']
            costs.append(dict(study=name, batch=str(path.parent.relative_to(base)),
                              seconds=data['seconds'], charged_synapse_operations=data['charged_synapse_operations']))
    with (destination / 'lifetimes.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def rates(name, arm):
        selected = [r for r in rows if r['study'] == name and r['arm'] == arm]
        assert selected, (name, arm)
        return [r['exact'] / r['queries'] for r in selected]

    paired = {n: rates('paired-coverage-confirmation', n) for n in ('4', '16', '64', '256')}
    causal = {n: rates('coverage-causal-acquisition', n) for n in ('correct', 'absent', 'misleading', 'opposite')}
    effects = {
        'coverage_256_minus_4': interval([h-l for h, l in zip(paired['256'], paired['4'])]),
        'coverage_256_minus_64': interval([h-l for h, l in zip(paired['256'], paired['64'])]),
        'correct_minus_absent': interval([h-l for h, l in zip(causal['correct'], causal['absent'])]),
        'misleading_opposite_minus_bound': interval([h-l for h, l in zip(causal['opposite'], causal['misleading'])]),
    }
    coverage = []
    base = RUNS / 'diagnostics/2026-09-09-coverage-panel-characterization'
    for i in range(8):
        path = base / f'{i}-trace.jsonl.gz'
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        trace = [json.loads(line) for line in gzip.decompress(raw).decode().splitlines()]
        demos = [[r['teaching_target'] for r in e] for e in episodes(trace[1:], 'learning')]
        queries = [[r['observation'] for r in e if r['expected_action'] is None][-2:]
                   for e in episodes(trace[1:], 'probe')]
        words = [tuple(d[5:7]) for d in demos]
        name = ''.join(demos[0][:4])
        op = 'copy' if demos[0][5:7] == demos[0][8:10] else 'reve'
        assert len(set(words)) == 256 and len(queries) == 32
        assert not set(words).intersection(map(tuple, queries))
        for n in (4, 16, 64, 256):
            chars = set(c for w in words[:n] for c in w)
            counts = [Counter(w[j] for w in words[:n]) for j in range(2)]
            coverage.append(dict(lifetime=i, name=name, operation=op, demos=n,
                unique_characters=len(chars), unique_per_position=[len(c) for c in counts],
                query_both_characters_seen=sum(all(c in chars for c in q) for q in queries),
                query_both_positions_seen=sum(all(q[j] in counts[j] for j in range(2)) for q in queries)))
    # Exact integer certificate for the four required positive margins in the
    # additive-context proof. Variables: d(ab), d(ba), v(copy), v(reverse).
    coefficients = [[1, 0, 1, 0], [-1, 0, 0, -1], [0, -1, -1, 0], [0, 1, 0, 1]]
    coefficient_sum = [sum(row[j] for row in coefficients) for j in range(4)]
    assert coefficient_sum == [0] * 4
    proof = dict(variables=['d(ab)', 'd(ba)', 'v(copy)', 'v(reverse)'],
        required_margin_coefficients=coefficients, sum=coefficient_sum,
        uniform_full_domain_first_letter_upper_bound=dict(numerator=1027, denominator=1352),
        scope='Additively separable name/word logits, frozen probe weights; not a finite-panel score bound.')
    summary = dict(paired=paired, causal=causal, descriptive_effect_intervals=effects,
                   posthoc_coverage=coverage, additive_certificate=proof, costs=costs,
                   cost_scope='Eight named studies including repeats, plans and separate completion; excludes earlier pilots, compilation, extraction and environment-only audits.',
                   total_seconds=sum(c['seconds'] for c in costs),
                   total_charged_synapse_operations=sum(c['charged_synapse_operations'] for c in costs))
    for filename, data in [('summary.json', summary), ('source-sha256.json', sources)]:
        (destination / filename).write_text(json.dumps(data, indent=2) + '\n')
    (destination / 'analysis.py').write_bytes(Path(__file__).read_bytes())
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout='constrained')
        for axis, data, labels, title in [
            (axes[0], paired, ['4 × 128', '16 × 32', '64 × 8', '256 × 2'], 'A. Equal exposure, identical queries'),
            (axes[1], causal, ['Correct', 'Absent', 'Wrong demos\nbound score', 'Wrong demos\nopposite score'], 'B. Demonstrations determine execution')]:
            matrix = list(data.values())
            for i in range(8):
                axis.plot(range(4), [100*x[i] for x in matrix], color='#8293a0', alpha=.45, linewidth=.8, marker='o', markersize=3)
            axis.plot(range(4), [100*sum(x)/len(x) for x in matrix], color='#146c94', linewidth=2.5, marker='o', markersize=6)
            axis.set_xticks(range(4), labels, fontsize=9)
            axis.set_title(title, fontsize=11)
            axis.set_ylim(-3, 104)
            axis.grid(axis='y', alpha=.2)
            axis.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Complete autonomous answers (%)')
        axes[0].set_xlabel('Distinct demonstrations × passes\n512 presentations in every arm')
        axes[1].set_xlabel('Eight fresh lifetimes per panel; 32 queries each\nThin lines: lifetimes. Thick line: mean.')
        for extension in ('svg', 'pdf', 'png'):
            fig.savefig(destination / f'coverage-and-causality.{extension}', dpi=180)
        plt.close(fig)
    print(json.dumps({'effects': effects, 'seconds': summary['total_seconds'],
                      'charged_synapse_operations': summary['total_charged_synapse_operations'],
                      'position_covered_queries_at_64': [r['query_both_positions_seen'] for r in coverage if r['demos'] == 64]}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    run(args.destination.resolve(), args.plot)
