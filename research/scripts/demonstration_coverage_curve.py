#!/usr/bin/env python3
"""Exposure-matched coverage curve for an unchanged generic history readout."""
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
    runner = Runner(dest, max_seconds=20, max_work=250_000_000)
    cli = str(ROOT / 'target/release/cli')
    common = ['--seed', '93131', '--workers', '1', '--sealed-instances', '4',
              '--sealed-rollouts', '1', '--predictive-coding', 'true',
              '--action-selection', 'greedy', '--word-len', '2', '--queries', '32',
              '--distinct-words', 'true', '--probe-feedback', 'autonomous',
              '--learn-from-probe-context', 'false']
    scores = {}
    for op in ('copy', 'reve'):
        scores[op] = {}
        for demos in (4, 16, 64, 256):
            options = common + ['--ops', op, '--demos', str(demos), '--learning-passes', str(512 // demos)]
            runner.call(f'{op}/{demos}-plan', [cli, 'ecology', 'symbolic', 'plan',
                '--population', '2', '--generations', '1', '--exact-elites', '1',
                '--training-instances', '1', '--development-instances', '1'] + options, measured=False)
            data = runner.call(f'{op}/{demos}', [cli, 'ecology', 'symbolic', 'evaluate', str(path)] +
                               options + ['--per-instance', 'true'])
            scores[op][str(demos)] = dict(primary=data['sealed']['primary'],
                                        per_instance=data['per_instance'])
            print(op, demos, data['sealed']['primary']['exact_string_rate'], flush=True)
    save(dest / 'summary.json', dict(scores=scores, seconds=runner.seconds,
                                   charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    run(p.parse_args().destination.resolve())
