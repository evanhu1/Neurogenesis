#!/usr/bin/env python3
"""Generic mixed-selectivity features formed from history and random context."""
import argparse
import copy
import math
import random
from pathlib import Path
from temporal_readout_screen import genome
from cognitive_routing_controls import provenance
from mushroom_body_feasibility import ROOT, HIDDEN, ACTION, Runner, innovation, save


def gated_genome(seed=7):
    g = genome()
    g['plasticity'].update(initial_learning_rate=.01, max_weight_delta_per_tick=.01)
    b = g['brain']
    rng = random.Random(seed)
    def node(index, bias=0., tau=.1):
        identifier = HIDDEN + index
        b['hidden_nodes'].append(dict(id=str(identifier), bias=bias,
            log_time_constant=math.log(tau), activation_fn='step', plasticity_receptor=0.,
            feedback_receptors=[0.] * 16))
        return identifier
    def edge(pre, post, w, plastic=0.):
        b['edges'].append(dict(innovation=str(innovation(pre, post, False)),
            pre_node_id=str(pre), post_node_id=str(post), timing='current_tick',
            weight=w, plasticity_coefficient=plastic, enabled=True))
    gates = [node(112 + j, tau=8.) for j in range(8)]
    for gate in gates:
        for symbol in range(28):
            edge(symbol, gate, rng.choice((-1., 1.)))
    for h in range(112):
        for j, gate in enumerate(gates):
            conjunction = node(120 + h * 8 + j, bias=-1.5)
            edge(HIDDEN + h, conjunction, 1.)
            edge(gate, conjunction, 1.)
            for a in range(28):
                edge(conjunction, ACTION + a, .001, 1.)
    b['edges'].sort(key=lambda e: int(e['innovation']))
    return g


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    slow = gated_genome()
    fast = copy.deepcopy(slow)
    for n in fast['brain']['hidden_nodes'][112:120]:
        n['log_time_constant'] = math.log(.1)
    off = copy.deepcopy(slow)
    off['plasticity']['initial_learning_rate'] = 0.
    runner = Runner(dest, max_seconds=20, max_work=350_000_000)
    cli = str(ROOT / 'target/release/cli')
    options = ['--seed', '93211', '--workers', '1', '--sealed-instances', '2',
        '--sealed-rollouts', '1', '--predictive-coding', 'true', '--action-selection', 'greedy',
        '--word-len', '2', '--queries', '32', '--distinct-words', 'true',
        '--probe-feedback', 'autonomous', '--learn-from-probe-context', 'false',
        '--ops', 'copy,reve', '--bindings', 'scrambled', '--interleaved-operations', 'true',
        '--demos', '256', '--learning-passes', '2']
    runner.call('plan', [cli, 'ecology', 'symbolic', 'plan', '--population', '2', '--generations', '1',
        '--exact-elites', '1', '--training-instances', '1', '--development-instances', '1'] + options,
        measured=False)
    results = {}
    for name, g in [('slow', slow), ('fast', fast), ('off', off)]:
        p = dest / 'genomes' / f'{name}.json'
        save(p, g)
        data = runner.call(name, [cli, 'ecology', 'symbolic', 'evaluate', str(p)] +
                           options + ['--per-instance', 'true'])
        results[name] = dict(primary=data['sealed']['primary'], per_instance=data['per_instance'])
        print(name, data['sealed']['primary']['exact_string_rate'], flush=True)
    save(dest / 'summary.json', dict(results=results, seconds=runner.seconds,
                                    charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    run(p.parse_args().destination.resolve())
