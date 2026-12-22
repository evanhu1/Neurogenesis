#!/usr/bin/env python3
"""One prespecified confidence intervention, including a logit-update control."""
import argparse
from pathlib import Path
from temporal_readout_screen import genome
from cognitive_routing_controls import provenance
from mushroom_body_feasibility import ROOT, Runner, save


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    runner = Runner(dest, max_seconds=10, max_work=140_000_000)
    cli = str(ROOT / 'target/release/cli')
    options = ['--seed', '93191', '--workers', '1', '--sealed-instances', '4',
        '--sealed-rollouts', '1', '--predictive-coding', 'true', '--action-selection', 'greedy',
        '--word-len', '3', '--queries', '32', '--distinct-words', 'true',
        '--probe-feedback', 'autonomous', '--learn-from-probe-context', 'false',
        '--ops', 'reve', '--demos', '256', '--learning-passes', '2']
    runner.call('plan', [cli, 'ecology', 'symbolic', 'plan', '--population', '2', '--generations', '1',
        '--exact-elites', '1', '--training-instances', '1', '--development-instances', '1'] + options,
        measured=False)
    results = {}
    for name, temp, eta, delta in [('baseline', 1., .1, .1), ('low', .1, .1, .1),
                                  ('matched', .1, .01, .01)]:
        g = genome(6)
        g['plasticity'].update(action_temperature_scale=temp, initial_learning_rate=eta,
                               max_weight_delta_per_tick=delta)
        path = dest / 'genomes' / f'{name}.json'
        save(path, g)
        data = runner.call(name, [cli, 'ecology', 'symbolic', 'evaluate', str(path)] +
                           options + ['--per-instance', 'true'])
        results[name] = dict(primary=data['sealed']['primary'], per_instance=data['per_instance'])
        print(name, data['sealed']['primary']['exact_string_rate'], flush=True)
    save(dest / 'summary.json', dict(results=results, seconds=runner.seconds,
                                    charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    run(p.parse_args().destination.resolve())
