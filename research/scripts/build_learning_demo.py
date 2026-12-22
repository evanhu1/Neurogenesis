#!/usr/bin/env python3
"""Build an offline visual replay from the causal-acquisition CLI traces."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'artifacts/research/runs/completed/2026-09-09-coverage-causal-acquisition'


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


def build(destination):
    arms, hashes = {}, {}
    for arm in ('correct', 'misleading', 'absent', 'opposite'):
        path = SOURCE / arm / 'stdout.json'
        raw = path.read_bytes()
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        assert data['trace_instance'] == 0 and data['trace_rollout'] == 0
        training, evaluation = [], []
        for episode in episodes(data['trace'], 'learning'):
            assert all(row['learned'] for row in episode)
            stream = [row['teaching_target'] for row in episode]
            answer = [row for row in episode if row['expected_action'] is not None]
            training.append(dict(name=''.join(stream[:4]), word=''.join(stream[5:7]),
                target=[row['expected_action'] for row in answer],
                prediction=[row['action'] for row in answer]))
        for episode in episodes(data['trace'], 'probe'):
            assert not any(row['learned'] for row in episode)
            prefix = [row['observation'] for row in episode if row['expected_action'] is None]
            answer = [row for row in episode if row['expected_action'] is not None]
            evaluation.append(dict(name=''.join(prefix[1:5]), word=''.join(prefix[-2:]),
                target=[row['expected_action'] for row in answer],
                prediction=[row['action'] for row in answer], success=episode[-1]['trial_outcome']))
        assert len(evaluation) == 32
        assert sum(q['success'] for q in evaluation) == data['per_instance'][0]['successful_trials']
        assert not {d['word'] for d in training}.intersection(q['word'] for q in evaluation)
        arms[arm] = dict(training=training, evaluation=evaluation)
    for arm in ('misleading', 'absent', 'opposite'):
        assert [(q['name'], q['word']) for q in arms[arm]['evaluation']] == [
            (q['name'], q['word']) for q in arms['correct']['evaluation']]
    for wrong, opposite in zip(arms['misleading']['evaluation'], arms['opposite']['evaluation']):
        assert wrong['prediction'] == opposite['prediction']
        wrong['demonstratedSuccess'] = opposite['success']
    del arms['opposite']
    payload = dict(arms=arms, panel=93141, lifetime=0, sources=hashes)
    template = ROOT / 'research/demos/learning.html'
    html = template.read_text().replace('__EXPERIMENT_DATA__', json.dumps(payload, separators=(',', ':')).replace('<', '\\u003c'))
    assert '__EXPERIMENT_DATA__' not in html
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'index.html').write_text(html)
    (destination / 'provenance.json').write_text(json.dumps(dict(sources=hashes,
        template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),
        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        panel=93141, lifetime=0, new_brain_evaluations=0), indent=2) + '\n')
    print(f'{destination / "index.html"} ({len(html.encode()):,} bytes)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    build(parser.parse_args().destination.resolve())
