"""Regenerate every numerical array used in the five published figures."""
from pathlib import Path
import csv
import numpy as np
import model as m

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data'
OUT.mkdir(exist_ok=True)
L, BETA, GAMMA, HC = m.L, m.BETA, m.GAMMA, m.HC
G, K, CC, T, N = m.G, m.K, m.CC, m.T, m.N
D, V, U, UB, A, ZMIN = m.D, m.V, m.U, m.UB, m.A, m.ZMIN


def duration(p):
    p = np.asarray(p, float)
    out = np.full_like(p, T)
    mid = (p > 0) & (p < 1)
    out[mid] = T / N * p[mid] / (-np.expm1(np.log1p(-p[mid]) / N))
    out[p >= 1] = T / N
    return out


def costs(p, d, v, budget, top_up):
    a_t = duration(p)
    rw = BETA * np.minimum(d, v / (1 + BETA))
    rr = BETA * np.minimum(d - budget, v / (1 + BETA))
    pure = CC * v * a_t + np.minimum(p * rw, G + K * budget + p * rr)
    pure_ll = CC * v * a_t + np.minimum(p * np.minimum(v - d, rw), G + K * budget + p * np.minimum(v - d + budget, rr))
    add = G + K * top_up + p * BETA * GAMMA * d + CC * ((v + top_up) * a_t + (v + top_up - (1 + BETA) * GAMMA * d) * (T - a_t))
    coarse = p * BETA * (np.minimum(d - budget, v / (1 + BETA)) - GAMMA * d) - (G + K * budget + CC * T * (v + budget))
    return pure, pure_ll, add, coarse


def main():
    u = np.linspace(0, UB, 500)
    np.savez_compressed(OUT / 'figure01.npz', u=u, h_add=L * (V + u) / D, h_repay=L * V / (D - u))

    e = np.linspace((ZMIN - 1) * 100 + 1e-6, (A - 1) * 100, 600)
    d = np.linspace(2000, 2710, 430)
    E, DD = np.meshgrid(e, d)
    z = 1 + E / 100
    b = 1 - L * z
    inside = (DD >= m.MD * np.maximum(1, 1 / z)) & (DD <= m.MD * A / z)
    margin = DD * (.3 * BETA * (np.minimum(1 - b, z / (1 + BETA)) - GAMMA) - (G / DD + K * b + CC * T * (z + b)))
    np.savez_compressed(OUT / 'figure02.npz', e=e, d=d, E=E, DD=DD, inside=inside, margin=margin)

    e = np.linspace((ZMIN - 1) * 100 + 1e-5, (A - 1) * 100 - 1e-5, 800)
    z = 1 + e / 100
    s = (np.maximum(1, 1 / z) + A / z) / 2
    d = m.MD * s
    b = (A - z + 1 - L * z) / 2
    xi = (A - z + b) / 2
    pure, pure_ll, add, _ = costs(.3, d, z * d, b * d, xi * d)
    uniform = .3 * BETA * np.minimum(1 - b, z / (1 + BETA)) * d - add
    inc = 100 * (pure - add) / d
    ll = 100 * np.maximum(0, pure_ll - add) / d
    ll[e <= 0] = np.nan
    ee = np.linspace(0, (A - 1) * 100, 900)
    bb = np.linspace(0, 17, 700)
    E, B = np.meshgrid(ee, bb / 100)
    Z = 1 + E / 100
    ss = (np.maximum(1, 1 / Z) + A / Z) / 2
    DD = m.MD * ss
    inside = (B > A - Z) & (B < 1 - L * Z) & (E > 0)
    rstar = np.minimum(1 - B, Z / (1 + BETA))
    cstar = G / DD + K * B + CC * T * (Z + B)
    sep = .3 * (np.minimum(E / 100, BETA * rstar) - BETA * GAMMA) - cstar
    eq = E / 100 <= BETA * GAMMA * (1 - B)
    np.savez_compressed(OUT / 'figure03.npz', e=e, d=d, b=b, xi=xi, uniform=uniform, inc=inc, ll=ll, ee=ee, E=E, B=B, inside=inside, sep=sep, eq=eq)

    p = np.linspace(0, .35, 900)
    pure, _, add, coarse = costs(p, D, V, UB, U)
    exact = pure - add
    b = np.linspace(A - V / D, 1 - L * V / D, 400)
    fees = np.linspace(0, 20, 360)
    X, F = np.meshgrid(100 * b, fees)
    B = X / 100
    threshold = (F / D + K * B + CC * T * (V / D + B)) / (BETA * (np.minimum(1 - B, V / D / (1 + BETA)) - GAMMA))
    np.savez_compressed(OUT / 'figure04.npz', p=p, coarse=coarse, exact=exact, b=b, X=X, F=F, threshold=threshold)

    eps_max = np.log(L * (V + U) / (HC * D))
    eps = np.linspace(0, eps_max, 600)
    eta = m.ACCOUNT['exit_probability_bound']
    q = np.log(2 / eta)
    sb = (np.sqrt(2 * (q + eps)) - np.sqrt(2 * q)) / np.sqrt(T)
    sigma = np.linspace(0, .02, 700)
    bands = np.array([m.band_cost(float(value), m.ACCOUNT['log_price_band']) for value in sigma])
    np.savez_compressed(OUT / 'figure05.npz', eps=eps, sigma_bound=sb, sigma=sigma, lower=bands[:, 0], upper=bands[:, 1], delta=bands[:, 2])

    with (OUT / 'numerical_results.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['quantity', 'value'])
        writer.writerows(m.numerical_results().items())
    print('Generated five complete figure datasets and numerical_results.csv.')


if __name__ == '__main__':
    main()
