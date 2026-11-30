"""Check reported numbers and every generated curve/grid against scalar formulas."""
import csv
import json
import math
from pathlib import Path
import numpy as np
import model as m

ROOT = Path(__file__).resolve().parent.parent


def close(value, reference, description, tolerance=2e-8):
    if not math.isfinite(float(value)) or abs(float(value) - float(reference)) > tolerance * max(1, abs(float(reference))):
        raise ValueError(f'{description}: calculated {value}, expected {reference}')


def main():
    expected = json.loads((ROOT / 'data' / 'reference_results.json').read_text(encoding='utf-8'))
    actual = m.numerical_results()
    for key, value in expected.items():
        close(actual[key], value, key)
    assert actual['p_0277_uniform_margin'] > 0
    assert actual['uniform_c_upper'] < .002844
    assert actual['uniform_band_gap_usd'] > 28.4
    with (ROOT / 'data' / 'numerical_results.csv').open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            close(row['value'], actual[row['quantity']], row['quantity'])

    count = 0
    with np.load(ROOT / 'data' / 'figure01.npz') as data:
        for u, h_add, h_repay in zip(data['u'], data['h_add'], data['h_repay']):
            close(h_add, m.L * (m.V + u) / m.D, 'top-up HF')
            close(h_repay, m.L * m.V / (m.D - u), 'repayment HF')
            count += 1

    # Evaluate all cells, including masked cells, so exported inputs are checked.
    with np.load(ROOT / 'data' / 'figure02.npz') as data:
        for e, debt, margin, inside in zip(data['E'].flat, data['DD'].flat, data['margin'].flat, data['inside'].flat):
            z = 1 + float(e) / 100
            b = 1 - m.L * z
            expected_margin = debt * (.3 * m.BETA * (min(1 - b, z / (1 + m.BETA)) - m.GAMMA)
                - (m.G / debt + m.K * b + m.CC * m.T * (z + b)))
            close(margin, expected_margin, 'account-region margin')
            assert bool(inside) == (debt >= m.MD * max(1, 1 / z) and debt <= m.MD * m.A / z)
            count += 1

    with np.load(ROOT / 'data' / 'figure03.npz') as data:
        for e, debt, budget, top_up, inc, uniform, ll in zip(data['e'], data['d'], data['b'], data['xi'], data['inc'], data['uniform'], data['ll']):
            z = 1 + float(e) / 100
            values = m.costs(.3, float(debt), float(debt * z), float(debt * budget), float(debt * top_up))
            close(inc, 100 * values['exact_gap'] / debt, 'incremental curve')
            close(uniform, values['uniform_actual_gap'], 'uniform curve')
            if e > 0:
                close(ll, 100 * max(0, values['ll_gap']) / debt, 'limited-liability curve')
                close(values['add_ll'], values['add'], 'top-up accounting on positive-equity slice')
            else:
                assert np.isnan(ll)
            count += 1
        for e, b, inside, sep, eq in zip(data['E'].flat, data['B'].flat, data['inside'].flat, data['sep'].flat, data['eq'].flat):
            e, b = float(e), float(b)
            z = 1 + e / 100
            debt = m.MD * (max(1, 1 / z) + m.A / z) / 2
            rstar = min(1 - b, z / (1 + m.BETA))
            cstar = m.G / debt + m.K * b + m.CC * m.T * (z + b)
            close(sep, .3 * (min(e / 100, m.BETA * rstar) - m.BETA * m.GAMMA) - cstar, 'LL separation boundary')
            assert bool(eq) == (e / 100 <= m.BETA * m.GAMMA * (1 - b))
            assert bool(inside) == (b > m.A - z and b < 1 - m.L * z and e > 0)
            count += 1

    with np.load(ROOT / 'data' / 'figure04.npz') as data:
        for p, coarse, exact in zip(data['p'], data['coarse'], data['exact']):
            result = m.costs(float(p))
            close(coarse, result['coarse_gap'], 'coarse probability curve')
            close(exact, result['exact_gap'], 'exact probability curve')
            count += 1
        for b, fee, threshold in zip(data['X'].flat, data['F'].flat, data['threshold'].flat):
            close(threshold, m.probability_threshold(float(b) / 100, float(fee)), 'fee-budget threshold')
            count += 1

    with np.load(ROOT / 'data' / 'figure05.npz') as data:
        for eps, bound in zip(data['eps'], data['sigma_bound']):
            close(bound, m.sigma_bound(float(eps)), 'sigma bound')
            count += 1
        for sigma, lower, upper, delta in zip(data['sigma'], data['lower'], data['upper'], data['delta']):
            values = m.band_cost(float(sigma), m.ACCOUNT['log_price_band'])
            for a, b in zip([lower, upper, delta], values):
                close(a, b, 'band-cost curve')
            count += 1

    eps = m.ACCOUNT['log_price_band']
    va = m.V + m.U
    c = (1 + m.BETA) * m.GAMMA * m.D
    assert math.exp(eps) * m.L * m.V < m.D - m.UB
    assert math.exp(eps) * m.L * m.V <= m.HC * m.MD
    assert m.D >= m.MD and va * math.exp(-eps) >= m.MV
    assert m.HC < m.L * va * math.exp(-eps) / m.D
    assert m.L * va * math.exp(eps) / m.D < 1
    assert m.L * (va * math.exp(-eps) - c * math.exp(2 * eps)) >= (1 - m.GAMMA) * m.D
    assert (1 - m.GAMMA) * m.D >= m.P['residual_debt_threshold']
    assert va * math.exp(-eps) - c >= m.P['residual_collateral_threshold']
    print(f'PASS: {len(expected)} reference numbers, {count:,} curve/grid points, and price-band conditions G1--G4.')


if __name__ == '__main__':
    main()
