#!/usr/bin/env python3
"""Generic temporal basis control: no task-specific output mapping."""
import argparse
import copy
import math
from pathlib import Path
from cognitive_routing_controls import provenance
from mushroom_body_feasibility import ROOT, HIDDEN, ACTION, Runner, innovation, make_genome, save


def genome(depth=4):
    g = make_genome(7)['direct']
    b = g['brain']
    b['hidden_nodes'], b['edges'], b['feedback_channels'] = [], [], []
    for lag in range(depth):
        for symbol in range(28):
            node = HIDDEN + lag * 28 + symbol
            b['hidden_nodes'].append(dict(id=str(node), bias=0.,
                log_time_constant=math.log(.1), activation_fn='saturating_linear',
                plasticity_receptor=0., feedback_receptors=[0.] * 16))
            pre = symbol if lag == 0 else node - 28
            b['edges'].append(dict(innovation=str(innovation(pre, node, lag > 0)),
                pre_node_id=str(pre), post_node_id=str(node),
                timing='current_tick' if lag == 0 else 'previous_tick',
                weight=1., plasticity_coefficient=0., enabled=True))
            for action in range(28):
                post = ACTION + action
                b['edges'].append(dict(innovation=str(innovation(node, post, False)),
                    pre_node_id=str(node), post_node_id=str(post), timing='current_tick',
                    weight=.001, plasticity_coefficient=1., enabled=True))
    b['edges'].sort(key=lambda e: int(e['innovation']))
    return g


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    provenance(dest)
    runner = Runner(dest, max_seconds=20, max_work=250_000_000)
    paths = {}
    for name, g in [('four', genome()), ('three', genome(3)), ('off', genome())]:
        if name == 'off':
            g['plasticity']['initial_learning_rate'] = 0.
        path = dest / 'genomes' / f'{name}.json'
        save(path, g)
        paths[name] = str(path)
    cli = str(ROOT / 'target/release/cli')
    common = ['--seed', '93121', '--workers', '1', '--sealed-instances', '2',
              '--sealed-rollouts', '1', '--predictive-coding', 'true',
              '--action-selection', 'greedy', '--word-len', '2', '--queries', '32',
              '--distinct-words', 'true', '--probe-feedback', 'autonomous',
              '--learn-from-probe-context', 'false']
    scores = {}
    for op in ('copy', 'reve'):
        scores[op] = {}
        for name, source, demos, passes in [('coverage', 'four', 64, 8),
                ('repetition', 'four', 4, 128), ('off', 'off', 64, 8), ('three', 'three', 64, 8)]:
            options = common + ['--ops', op, '--demos', str(demos), '--learning-passes', str(passes)]
            runner.call(f'{op}/{name}-plan', [cli, 'ecology', 'symbolic', 'plan',
                '--population', '2', '--generations', '1', '--exact-elites', '1',
                '--training-instances', '1', '--development-instances', '1'] + options, measured=False)
            args = [cli, 'ecology', 'symbolic', 'evaluate', paths[source]] + options + ['--per-instance', 'true']
            if name == 'coverage':
                args += ['--trace-instance', '0']
            data = runner.call(f'{op}/{name}', args)
            scores[op][name] = data['sealed']['primary']
            print(op, name, scores[op][name]['probe_content_accuracy'],
                  scores[op][name]['exact_string_rate'], flush=True)
    save(dest / 'summary.json', dict(scores=scores, seconds=runner.seconds,
                                    charged_synapse_operations=runner.work))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    run(p.parse_args().destination.resolve())
