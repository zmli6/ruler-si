"""Decision replay: re-decide every comparison of recorded searches with Ruler-SI and with the optimizers' own rules.

    python scripts/replay.py --runs data/runs [--order data/order.json] [--gate-overrides overrides.json] [--out results/replay.json]

``--runs``: directory of run records (docs/data_format.md). ``--gate-overrides``: optional JSON mapping run ids to gate models
(same fields as ruler_si/assets/gate.json), e.g. leave-one-run-out models for the runs the deployed gate was trained on.
Prints the pooled table (gain captured, recall, FAR, tokens relative to the native rule) with bootstrap intervals over runs.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ruler_si.constants import TAU  # noqa: E402
from ruler_si.data import load_dir  # noqa: E402
from ruler_si.gate import GateModel  # noqa: E402
from ruler_si.metrics import bootstrap, difference_ci, run_denominators, run_sums  # noqa: E402
from ruler_si.search import native_run, replay_run  # noqa: E402

FMT = {'gain_captured': 100, 'recall': 100, 'far': 100, 'tokens_vs_native': 1}


def one(job):
    run, gate, tau = job
    nat = native_run(run)
    return {'run_id': run.run_id, 'optimizer': run.meta.get('optimizer'), 'den': run_denominators(run, nat),
            'native': run_sums(run, nat).tolist(), 'ruler_si': run_sums(run, replay_run(run, gate=gate, tau=tau)).tolist()}


def show(boot, label, *, omit_recall=False):
    print(f'\n{label}')
    print(f"{'rule':<10}" + ''.join(f'{k:>26}' for k in FMT))
    for rule in ('native', 'ruler_si'):
        cells = []
        for k, s in FMT.items():
            if omit_recall and k == 'recall':
                cells.append('omitted (few positives)')
                continue
            x = boot[rule][k]
            cells.append(f"{s * x['point']:.3g} [{s * x['ci'][0]:.3g}, {s * x['ci'][1]:.3g}]")
        print(f'{rule:<10}' + ''.join(f'{c:>26}' for c in cells))
    d, ci = difference_ci(boot, 'native', 'ruler_si', 'gain_captured')
    print(f'native minus Ruler-SI, gain captured: {100 * d:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--order')
    ap.add_argument('--gate-overrides')
    ap.add_argument('--tau', type=float, default=TAU)
    ap.add_argument('--procs', type=int, default=3)
    ap.add_argument('--out')
    a = ap.parse_args()
    ov = {k: GateModel.from_dict(v) for k, v in json.loads(Path(a.gate_overrides).read_text()).items()} if a.gate_overrides else {}
    runs = load_dir(a.runs, a.order)
    jobs = [(r, [ov[r.run_id]] if r.run_id in ov else None, a.tau) for r in runs]
    with ProcessPoolExecutor(a.procs) as ex:
        res = list(ex.map(one, jobs))
    dens = [r['den'] for r in res]
    rules = {m: [r[m] for r in res] for m in ('native', 'ruler_si')}
    show(bootstrap(rules, dens), f'all runs ({len(res)})')
    for opt in sorted({r['optimizer'] for r in res if r['optimizer']}):
        ii = [i for i, r in enumerate(res) if r['optimizer'] == opt]
        show(bootstrap({m: [v[i] for i in ii] for m, v in rules.items()}, [dens[i] for i in ii]),
             f'{opt} ({len(ii)})', omit_recall=(opt == 'harnessfix'))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=0))


if __name__ == '__main__':
    main()
