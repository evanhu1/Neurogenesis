#!/usr/bin/env python3
"""Frozen architecture comparison and separately registered length transfer."""
import argparse
from pathlib import Path
from temporal_readout_screen import genome
from cognitive_routing_controls import variants, provenance
from mushroom_body_feasibility import ROOT, SEEDS, Runner, save


def run(dest, transfer=False):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    runner = Runner(dest, max_seconds=15, max_work=160_000_000)
    arms = {'four': genome()}
    if transfer:
        arms['six'] = genome(6)
    else:
        arms['three'] = genome(3)
        arms.update({f'motif-{seed}': variants(seed)['reference'] for seed in SEEDS})
    paths = {}
    for name, g in arms.items():
        p = dest / 'genomes' / f'{name}.json'
        save(p, g)
        paths[name] = str(p)
    cli = str(ROOT / 'target/release/cli')
    common = ['--seed', '93181' if transfer else '93171', '--workers', '1',
              '--sealed-instances', '4', '--sealed-rollouts', '1', '--predictive-coding', 'true',
              '--action-selection', 'greedy', '--word-len', '3' if transfer else '2',
              '--queries', '32', '--distinct-words', 'true', '--probe-feedback', 'autonomous',
              '--learn-from-probe-context', 'false', '--demos', '256', '--learning-passes', '2']
    results = {}
    for op in (('copy', 'reve') if transfer else ('reve',)):
        options = common + ['--ops', op]
        runner.call(f'{op}-plan', [cli, 'ecology', 'symbolic', 'plan', '--population', '2',
            '--generations', '1', '--exact-elites', '1', '--training-instances', '1',
            '--development-instances', '1'] + options, measured=False)
        results[op] = {}
        for name, path in paths.items():
            data = runner.call(f'{op}/{name}', [cli, 'ecology', 'symbolic', 'evaluate', path] +
                               options + ['--per-instance', 'true'])
            results[op][name] = dict(primary=data['sealed']['primary'], per_instance=data['per_instance'])
            print(op, name, data['sealed']['primary']['exact_string_rate'], flush=True)
    save(dest / 'summary.json', dict(results=results, seconds=runner.seconds,
                                    charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    p.add_argument('--transfer', action='store_true')
    args = p.parse_args()
    run(args.destination.resolve(), args.transfer)
