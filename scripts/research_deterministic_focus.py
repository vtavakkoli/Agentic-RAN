"""Focused deterministic-first Agentic-RAN experiment (toy simulator only).
Run with the existing final-algorithms image, and a trusted previous PA-SPI archive.
Does not train PPO, CQL, CVaR or PA-SPI, or use previous held-out outcomes to tune.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata as md
import itertools
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits, threadpool_info
from agentic_ran.research_paspi_campaign import evaluate, greedy, _reference
from agentic_ran.research_pulse_anchored_spi import TEST_SCENARIOS, TRAIN_SCENARIOS
from agentic_ran.research_twin_environment import ACTIONS, SLA_QUEUE_LIMITS

METHODS = ('pulse_ran', 'pa_spi', 'maxweight', 'lyapunov_dpp', 'channel_queue_greedy')
BASE = 910_000_019
STRIDE = 1_000_003
TEST_OFFSET = 400_000_000
SLICE_METRICS = ('sla_embb', 'sla_mmtc', 'sla_urllc')
METRICS = ('reward', 'sla', *SLICE_METRICS, 'switch_rate', 'max_violation_streak',
           'decision_p50_ms', 'decision_p95_ms', 'decision_p99_ms')
WEIGHTS = {'uniform': np.ones(3), 'sla_normalized': 1 / SLA_QUEUE_LIMITS**2,
           'reward_relative': np.array([.065, .04, .24]) / .065}
V_GRID = (0., .1, .3, 1., 3., 10.)
N = len(ACTIONS)


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def nominal_service(state):
    q, d, ch = np.split(np.asarray(state, dtype=float), 3)
    mu = 3.0 * ACTIONS * ch / (1 + .055 * q)
    return q, d, mu


def maxweight(state, previous, t):
    """Classical unweighted MaxWeight on the shared discrete allocation set."""
    q, _, mu = nominal_service(state)
    return int(np.argmax(mu @ q))


def dpp(state, previous, t, *, weight='uniform', V=1.):
    """Minimize a nominal quadratic Lyapunov drift upper bound plus penalty.
    No access to true shifted dynamics or future random disturbances.
    L(q)=.5 sum_i w_i q_i^2; q'=[q+d-mu]_+.
    Delta L <= sum_i w_i[q_i(d_i-mu_i)+.5(d_i-mu_i)^2].
    Penalty: original reward's violation, allocation and switching terms.
    """
    q, d, mu = nominal_service(state)
    delta = d - mu
    qnext = np.maximum(0., q + delta)
    drift = (q * delta + .5 * delta**2) @ WEIGHTS[weight]
    cost = ((qnext > SLA_QUEUE_LIMITS) @ np.array([.20, .12, .65])
            + .028 * (ACTIONS**2).sum(axis=1)
            + .055 * (np.arange(N) != previous))
    return int(np.argmin(drift + V * cost))


def new_seed(run, i, validation=False):
    return BASE + run * STRIDE + (0 if validation else TEST_OFFSET) + i * 997


def verify_source(source, runs, steps):
    """Check protocol and frozen model files before unpickling trusted data."""
    manifest = json.loads((source / 'artifact_sha256.json').read_text())
    def checked(rel):
        p = source / rel
        if digest(p) != manifest.get(rel):
            raise ValueError(f'Archive hash mismatch: {rel}')
        return p
    proto = json.loads(checked('protocol_frozen.json').read_text())
    if proto.get('smoke') or proto['training_runs'] != 20 or proto['steps'] != steps:
        raise ValueError('Expected full 20-run source protocol with matching horizon')
    if tuple(proto['scenarios']) != tuple(TEST_SCENARIOS):
        raise ValueError('Source scenario mismatch')
    old_test = {proto['base_seed'] + j * 1_000_003 + 50_000_000 + i * 997
                for j in range(proto['training_runs']) for i in range(proto['test_seeds'])}
    # New validation and test families are also far outside the original training/calibration ranges.
    if any(new_seed(j, i, validation=v) in old_test for j in range(runs)
           for i in range(1000) for v in (False, True)):
        raise ValueError('Unexpected overlap with original evaluation seed family')
    for run in range(runs):
        folder = f'training_run_{run:02d}'
        p = checked(f'{folder}/pa_spi.joblib')
        sel = json.loads(checked(f'{folder}/frozen_selection.json').read_text())
        if sel['models']['pa_spi.joblib'] != digest(p):
            raise ValueError('Frozen model hash mismatch')
    return proto, digest(source / 'artifact_sha256.json')


def validate_dpp(run, count, steps):
    pairs = [(TRAIN_SCENARIOS[i % len(TRAIN_SCENARIOS)], new_seed(run, i, True)) for i in range(count)]
    results = []
    for w, v in itertools.product(WEIGHTS, V_GRID):
        policy = lambda s, p, t: dpp(s, p, t, weight=w, V=v)
        rows = [evaluate(policy, s, seed, steps)[0] for s, seed in pairs]
        results.append({'weight': w, 'V': v, 'reward': float(np.mean([r['reward'] for r in rows])),
                        **{m: float(np.mean([r[m] for r in rows])) for m in SLICE_METRICS}})
    # Predefined objective: maximize validation mean return. First grid item wins exact ties.
    selected = max(results, key=lambda x: x['reward'])
    return selected, results


def run_block(args):
    run, source, output, seeds, steps, val_count = args
    import torch
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        folder = output / f'training_run_{run:02d}'
        folder.mkdir()
        original = source / f'training_run_{run:02d}'
        frozen = json.loads((original / 'frozen_selection.json').read_text())
        # Avoid silently using incompatible scikit-learn pickles.
        from sklearn.exceptions import InconsistentVersionWarning
        with warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            spi = joblib.load(original / 'pa_spi.joblib')  # trusted own archive ONLY
        if not np.isclose(spi.margin, frozen['chosen_margin'], rtol=0, atol=1e-12):
            raise ValueError('PA-SPI margin differs from original frozen selection')
        selected, validation = validate_dpp(run, val_count, steps)
        w, v = selected['weight'], selected['V']
        write_json(folder / 'selection.json', {'chosen_dpp': selected, 'validation': validation,
                   'pa_spi_model_sha256': digest(original / 'pa_spi.joblib'),
                   'pa_spi_margin': float(spi.margin), 'threads': threadpool_info()})
        policies = {'pulse_ran': _reference, 'pa_spi': spi.decide, 'maxweight': maxweight,
                    'lyapunov_dpp': lambda s, p, t: dpp(s, p, t, weight=w, V=v),
                    'channel_queue_greedy': greedy}
        # Warm every policy once outside measured test data; never update the policies.
        for name in METHODS:
            evaluate(policies[name], TRAIN_SCENARIOS[0], new_seed(run, val_count, True), 5)
        rows = []
        trace_fields = ['train_run','method','scenario','seed','step','action','receipt','reward',
                        'sla_embb','sla_mmtc','sla_urllc','action_changed','decision_ms',
                        'anchor','reason','state_support','support_distance','eligible_fraction','gain_lcb','risk_upper_max']
        with gzip.open(folder / 'steps.csv.gz', 'wt', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=trace_fields, extrasaction='ignore')
            writer.writeheader()
            for si, scenario in enumerate(TEST_SCENARIOS):
                for i in range(seeds):
                    seed = new_seed(run, i)
                    # Rotate method order to reduce systematic timing/order bias.
                    offset = (run + si + i) % len(METHODS)
                    for name in METHODS[offset:] + METHODS[:offset]:
                        row, trace = evaluate(policies[name], scenario, seed, steps, trace=True)
                        lat = np.array([r['decision_ms'] for r in trace])
                        if len(trace) != steps or not all(r['receipt'] for r in trace):
                            raise ValueError('Missing toy receipts')
                        rows.append({'train_run': run, 'method': name, **row,
                                     'decision_p50_ms': float(np.quantile(lat, .5)),
                                     'decision_p99_ms': float(np.quantile(lat, .99))})
                        writer.writerows({'train_run': run, 'method': name, 'scenario': scenario, 'seed': seed, **r}
                                         for r in trace)
        pd.DataFrame(rows).to_csv(folder / 'episodes.csv.gz', index=False, compression='gzip')
        print(f'Block {run:02d}: {len(rows)} episodes; DPP={w}, V={v}', flush=True)
        return str(folder / 'episodes.csv.gz')


def ci(x, seed):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(len(x), size=(20_000, len(x)))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [.025, .975])]


def sign_flip(x, seed):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    stats = (rng.choice([-1., 1.], size=(100_000, len(x))) * x).mean(axis=1)
    return float((1 + np.count_nonzero(np.abs(stats) >= abs(x.mean()) - 1e-12)) / (len(stats) + 1))


def summarize(frame, runs, seeds, steps, output):
    keys = ['train_run', 'scenario', 'seed']
    expected = runs * seeds * len(TEST_SCENARIOS) * len(METHODS)
    assert len(frame) == expected and not frame.duplicated(keys + ['method']).any()
    assert frame.groupby(keys).method.nunique().eq(len(METHODS)).all()
    assert frame.groupby(keys).initial_hash.nunique().eq(1).all()
    assert frame.groupby(['train_run','scenario','method']).size().eq(seeds).all()
    assert set(frame.method) == set(METHODS) and set(frame.scenario) == set(TEST_SCENARIOS)
    assert frame.receipt_fraction.eq(1).all() and frame.steps.eq(steps).all()
    assert np.isfinite(frame[list(METRICS)]).all().all()
    mean = frame.groupby(['train_run','method'])[list(METRICS)].mean().reset_index()
    ranking = mean.groupby('method')[list(METRICS)].mean().reset_index()
    tail = frame.groupby(['train_run','method']).reward.agg(
        p05=lambda x: float(x.quantile(.05)),
        cvar05=lambda x: float(np.sort(x)[:max(1, int(np.ceil(.05 * len(x))))].mean())).reset_index()
    ranking = ranking.merge(tail.groupby('method')[['p05','cvar05']].mean().reset_index(), on='method').sort_values('reward', ascending=False)
    scenario = frame.groupby(['train_run','scenario','method'])[list(METRICS)].mean().reset_index().groupby(['scenario','method'])[list(METRICS)].mean().reset_index()
    comparisons = []
    # Prespecified two-sided comparisons; don't require PULSE to win. Holm across all 7 contrasts.
    pairs = [('pulse_ran', m) for m in METHODS if m != 'pulse_ran'] + [('pa_spi', m) for m in ('maxweight','lyapunov_dpp','channel_queue_greedy')]
    pivot = {m: mean.pivot(index='train_run', columns='method', values=m) for m in ('reward', *SLICE_METRICS)}
    for j, (a, b) in enumerate(pairs):
        d = (pivot['reward'][a] - pivot['reward'][b]).to_numpy()
        risks = {m: ci((pivot[m][a]-pivot[m][b]).to_numpy(), BASE+100+j*10+i) for i,m in enumerate(SLICE_METRICS)}
        comparisons.append({'candidate': a, 'comparator': b, 'reward_delta': float(d.mean()),
                            'reward_ci95': ci(d, BASE+j), 'two_sided_p': sign_flip(d, BASE+500+j),
                            'block_wins': int((d>0).sum()), 'block_ties': int((d==0).sum()),
                            'per_slice_sla_delta_ci95': risks,
                            'descriptive_sla_margin_ok': all(z[1] <= .01 for z in risks.values())})
    adj = 0.
    for i, item in enumerate(sorted(comparisons, key=lambda x:x['two_sided_p'])):
        adj = max(adj, min(1., (len(comparisons)-i)*item['two_sided_p']))
        item['holm_p'] = adj
    for name, table in [('rankings', ranking), ('scenario_means', scenario), ('block_means', mean)]:
        table.to_csv(output / f'{name}.csv', index=False)
    return ranking, comparisons


def environment():
    cpu = platform.processor()
    try:
        cpu = next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
    except (OSError, StopIteration): pass
    def read(path):
        try: return Path(path).read_text().strip()
        except OSError: return None
    versions = {}
    for package in ('numpy','pandas','scipy','scikit-learn','joblib','torch','gymnasium','threadpoolctl'):
        try: versions[package] = md.version(package)
        except md.PackageNotFoundError: versions[package] = None
    return {'cpu_model': cpu, 'visible_cpu_count': os.cpu_count(), 'platform': platform.platform(),
            'python': sys.version, 'packages': versions, 'cgroup_cpu_max': read('/sys/fs/cgroup/cpu.max'),
            'cgroup_memory_max': read('/sys/fs/cgroup/memory.max'), 'meminfo': (read('/proc/meminfo') or '').splitlines()[:3],
            'threads_per_worker': 1, 'threadpools': threadpool_info()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if not 1 <= a.workers <= 20: p.error('workers must be 1..20')
    runs, seeds, steps, val = (2,4,32,6) if a.smoke else (20,100,32,24)
    source = a.source.resolve()
    proto, manifest = verify_source(source, runs, steps)
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    write_json(a.output/'protocol_frozen.json', {'schema':'deterministic-focus-v1', 'smoke':a.smoke,
        'source_manifest_sha256':manifest, 'source_protocol':proto, 'blocks':runs, 'seeds_per_block':seeds,
        'steps':steps, 'validation_episodes_per_block':val, 'workers':a.workers, 'methods':METHODS,
        'scenarios':TEST_SCENARIOS, 'validation_scenarios':TRAIN_SCENARIOS, 'seed_base':BASE,
        'seed_stride':STRIDE, 'test_offset':TEST_OFFSET, 'seed_increment':997,
        'dpp_weights':{k:x.tolist() for k,x in WEIGHTS.items()}, 'dpp_V_grid':V_GRID,
        'dpp_selection':'maximum validation mean reward; first grid entry on tie',
        'maxweight':'unweighted q dot nominal offered service; lowest index tie',
        'model_access':'same nominal service law for MaxWeight, DPP, greedy; no shifted dynamics oracle',
        'inference':'paired block means, 20k bootstrap, two-sided sign-randomization, Holm across seven contrasts',
        'risk_margin':'descriptive per-slice upper paired CI <= 0.01; not simultaneous or formal safety',
        'claim_scope':'synthetic queue model only; no physical NR or formal stability guarantee'})
    write_json(a.output/'environment.json', environment())
    tasks = [(j,source,a.output,seeds,steps,val) for j in range(runs)]
    if a.workers == 1: paths = [run_block(t) for t in tasks]
    else:
        from multiprocessing import get_context
        with ProcessPoolExecutor(max_workers=min(a.workers,runs), mp_context=get_context('spawn')) as pool:
            paths = list(pool.map(run_block,tasks))
    frame = pd.concat([pd.read_csv(x) for x in paths], ignore_index=True)
    ranking, comparisons = summarize(frame,runs,seeds,steps,a.output)
    write_json(a.output/'summary.json', {'smoke':a.smoke,'episodes':len(frame),'steps':int(frame.steps.sum()),
        'matched_groups':int(len(frame)/len(METHODS)), 'all_receipts_verified':True,
        'wall_seconds':time.time()-start,'rankings':ranking.to_dict('records'),'comparisons':comparisons,
        'timing_note':'mean of per-episode host policy-call percentiles; includes state copy; parallel workers can affect latency; no RIC or PHY latency',
        'smoke_note':'smoke is functional only, not publication evidence' if a.smoke else None})
    write_json(a.output/'artifact_sha256.json', {str(f.relative_to(a.output)):digest(f) for f in sorted(a.output.rglob('*')) if f.is_file()})
    print(ranking.to_string(index=False), flush=True)

if __name__ == '__main__':
    main()
