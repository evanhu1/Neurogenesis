#!/usr/bin/env python3
"""Small execution screen and teacher-forced transition ceiling diagnostic."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from cognitive_routing_controls import variants, provenance
from mushroom_body_feasibility import ROOT, SEEDS, Runner, save


def ceiling(rows, order):
    history = ['end'] * order
    counts = defaultdict(Counter)
    for row in rows:
        history = (history + [row['observation']])[-order:]
        counts[tuple(history)][row['expected_action']] += 1
    content = {key: Counter({v: n for v, n in c.items() if v != 'end'})
               for key, c in counts.items()}
    return dict(all_correct=sum(max(c.values()) for c in counts.values()),
                all_ticks=len(rows),
                content_correct=sum(max(c.values(), default=0) for c in content.values()),
                content_ticks=sum(sum(c.values()) for c in content.values()),
                ambiguous_contexts={str(k): dict(c) for k, c in counts.items() if len(c) > 1})


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    runner = Runner(dest, max_seconds=20, max_work=180_000_000)
    cli = str(ROOT / 'target/release/cli')
    paths = {}
    for seed in SEEDS:
        for name, genome in variants(seed).items():
            if name in ('reference', 'hidden_off', 'direct'):
                path = dest / 'genomes' / f'{seed}-{name}.json'
                save(path, genome)
                paths[seed, name] = str(path)
    common = ['--workers', '1', '--sealed-instances', '2', '--sealed-rollouts', '1',
              '--predictive-coding', 'true', '--action-selection', 'greedy']
    passage_opts = common + ['--seed', '93101', '--generalize', 'true', '--snippet-length', '24',
                             '--learning-passes', '16']
    plan = ['--population', '2', '--generations', '1', '--exact-elites', '1',
            '--training-instances', '1', '--development-instances', '1']
    runner.call('passage-plan', [cli, 'ecology', 'next-token', 'plan'] + plan + passage_opts,
                measured=False)
    ceilings = []
    for instance in range(2):
        data = runner.call(f'passage-{instance}', [cli, 'ecology', 'next-token', 'evaluate',
                           paths[7, 'reference']] + passage_opts + ['--per-instance', 'true',
                           '--trace-instance', str(instance)])
        rows = [r for r in data['trace'] if r['phase'] == 'probe']
        assert len(rows) == 25 and all(not r['learned'] for r in rows)
        ceilings.append(dict(instance=instance,
            passage=''.join(' ' if r['expected_action'] == 'space' else r['expected_action']
                            for r in rows if r['expected_action'] != 'end'),
            actual_content_correct=sum(r['action'] == r['expected_action'] for r in rows[:-1]),
            ceilings={str(k): ceiling(rows, k) for k in (1, 2, 3)}))
    save(dest / 'passage-ceilings.json', ceilings)
    options = common + ['--seed', '93111', '--learning-passes', '8', '--word-len', '2',
                        '--demos', '4', '--queries', '4', '--distinct-words', 'true',
                        '--probe-feedback', 'autonomous', '--learn-from-probe-context', 'true']
    scores = {}
    for op in ('copy', 'reve'):
        runner.call(f'{op}-plan', [cli, 'ecology', 'symbolic', 'plan'] + plan + options +
                    ['--ops', op], measured=False)
        scores[op] = {}
        for seed in SEEDS:
            scores[op][str(seed)] = {}
            for name in ('reference', 'hidden_off', 'direct'):
                data = runner.call(f'{op}/{seed}-{name}', [cli, 'ecology', 'symbolic', 'evaluate',
                                   paths[seed, name]] + options + ['--ops', op, '--per-instance', 'true'])
                scores[op][str(seed)][name] = data['sealed']['primary']
                print(op, seed, name, data['sealed']['primary']['probe_content_accuracy'],
                      data['sealed']['primary']['exact_string_rate'], flush=True)
        if not any(all(scores[op][str(s)][name]['exact_string_rate'] > .25 for s in SEEDS)
                   for name in ('reference', 'hidden_off', 'direct')):
            runner.call(f'{op}/failure-trace', [cli, 'ecology', 'symbolic', 'evaluate',
                        paths[7, 'reference']] + options + ['--ops', op, '--per-instance', 'true',
                                                         '--trace-instance', '0'])
    save(dest / 'summary.json', dict(scores=scores, seconds=runner.seconds,
                                   charged_synapse_operations=runner.work))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    run(parser.parse_args().destination.resolve())
