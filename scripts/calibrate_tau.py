"""Choose the gate threshold tau by conformal risk control on calibration runs.

    python scripts/calibrate_tau.py --runs data/runs --order data/calibration.json [--epsilon 0.0975362]

Every comparison is capped at its native sample and decided with the online minimum detectable gain; the loss is measured in
units of each setting's delta estimated from all comparisons of the calibration runs. The gate is the deployed model
unless --gate is given.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ruler_si.constants import EPSILON  # noqa: E402
from ruler_si.crc import calibrate, run_loss_curve, setting_key, setting_sigma, tau_grid  # noqa: E402
from ruler_si.data import load_dir  # noqa: E402
from ruler_si.gate import GateModel  # noqa: E402


def one(job):
    run, gate, loss_sigma = job
    return run_loss_curve(run, tau_grid(), gate=gate, loss_sigma=loss_sigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--order')
    ap.add_argument('--epsilon', type=float, default=EPSILON)
    ap.add_argument('--gate', help='gate model JSON (default: the deployed gate)')
    ap.add_argument('--procs', type=int, default=3)
    a = ap.parse_args()
    gate = [GateModel.from_dict(json.loads(Path(a.gate).read_text()))] if a.gate else None
    runs = load_dir(a.runs, a.order)
    unit = setting_sigma(runs)
    print('loss unit sigma_d per setting:', {f'{k[0]}/{k[1]}': round(v, 4) for k, v in unit.items()})
    with ProcessPoolExecutor(a.procs) as ex:
        curves = np.array(list(ex.map(one, [(r, gate, unit[setting_key(r)]) for r in runs])))
    T = tau_grid()
    tau, i, bound = calibrate(curves, T, a.epsilon)
    print(f'{len(runs)} calibration runs, epsilon {a.epsilon}')
    if tau is None:
        print('no feasible threshold: keep the gate off')
        return
    nxt = f'{bound[i + 1]:.6f}' if i + 1 < len(T) else 'n/a'
    print(f'tau = {tau} (grid index {i}), bound {bound[i]:.6f}, next bound {nxt}, gate-off bound {bound[0]:.6f}')


if __name__ == '__main__':
    main()
