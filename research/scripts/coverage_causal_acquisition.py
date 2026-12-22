#!/usr/bin/env python3
"""Paired randomized-binding acquisition audit of an unchanged frozen learner."""
import argparse
from pathlib import Path
from temporal_readout_screen import genome
from cognitive_routing_controls import provenance
from mushroom_body_feasibility import ROOT, Runner, save


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    path = dest / 'genome.json'
    save(path, genome())
    runner = Runner(dest, max_seconds=25, max_work=300_000_000)
    cli = str(ROOT / 'target/release/cli')
    common = ['--seed', '93141', '--workers', '1', '--sealed-instances', '8',
              '--sealed-rollouts', '1', '--predictive-coding', 'true',
              '--action-selection', 'greedy', '--word-len', '2', '--queries', '32',
              '--distinct-words', 'true', '--probe-feedback', 'autonomous',
              '--learn-from-probe-context', 'false', '--ops', 'copy,reve',
              '--bindings', 'scrambled', '--demos', '256', '--learning-passes', '2']
    runner.call('plan', [cli, 'ecology', 'symbolic', 'plan', '--population', '2',
        '--generations', '1', '--exact-elites', '1', '--training-instances', '1',
        '--development-instances', '1'] + common, measured=False)
    results = {}
    for name, demo, scoring in [('correct', 'correct', 'bound'), ('absent', 'none', 'bound'),
            ('misleading', 'misleading', 'bound'), ('opposite', 'misleading', 'opposite'),
            ('replay', 'correct', 'bound')]:
        results[name] = runner.call(name, [cli, 'ecology', 'symbolic', 'evaluate', str(path)] +
            common + ['--demonstrations', demo, '--score-binding', scoring,
                      '--per-instance', 'true', '--trace-instance', '0'])
        print(name, results[name]['sealed']['primary']['exact_string_rate'], flush=True)
    assert results['correct'] == results['replay']
    def visible(data):
        return [{k: r[k] for k in ('observation', 'action', 'action_logits', 'probabilities',
                                  'teaching_target', 'learned', 'phase', 'tick')} for r in data['trace']]
    assert visible(results['misleading']) == visible(results['opposite'])
    assert all(not r['learned'] for v in results.values() for r in v['trace'] if r['phase'] == 'probe')
    rates = {name: [i['successful_trials'] / i['completed_trials'] for i in d['per_instance']]
             for name, d in results.items()}
    gate = all(c >= .5 and c - a >= .25 and o - m >= .25 for c, a, o, m in
               zip(rates['correct'], rates['absent'], rates['opposite'], rates['misleading']))
    save(dest / 'summary.json', dict(rates=rates, gate=gate,
        exact_replay=True, misleading_visible_trace_equal=True, probe_learning=False,
        seconds=runner.seconds, charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    run(p.parse_args().destination.resolve())
