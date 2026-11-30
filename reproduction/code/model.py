"""Scalar calculations for the constant-price and price-band results.

Only the Python standard library is required. All monetary amounts use the debt
currency; time is in years. Parameters are read from the package root.
"""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent.parent
PARAMETERS = json.loads((ROOT / 'parameters.json').read_text(encoding='utf-8'))
P = PARAMETERS['protocol']
X = PARAMETERS['experiment']
ACCOUNT = PARAMETERS['representative_account']
L = P['liquidation_threshold']
BETA = P['liquidation_bonus']
GAMMA = P['low_cap']
HC = P['health_cutoff']
MD = P['debt_threshold']
MV = P['collateral_threshold']
G = X['fixed_fee']
K = X['proportional_fee']
CC = X['annual_carry_cost']
T = X['horizon_years']
N = X['candidate_steps']
D = ACCOUNT['debt']
V = ACCOUNT['collateral']
CASH = ACCOUNT['cash']
U = ACCOUNT['top_up']
UB = (CASH - G) / (1 + K)
A = HC / L
ZMIN = max(0, (A - 1) / (1 - L), A + GAMMA - 1)
PFAST = -math.expm1(-ACCOUNT['lambda_times_horizon'])


def duration(probability):
    """E[min(first candidate time, T)] on the discrete candidate clock."""
    if not 0 <= probability <= 1:
        raise ValueError('Probability must be in [0, 1].')
    if probability == 0:
        return T
    if probability == 1:
        return T / N
    step_probability = -math.expm1(math.log1p(-probability) / N)
    return T / N * probability / step_probability


def costs(probability, debt=D, collateral=V, budget=UB, top_up=U, fee=G):
    """Endpoint repay-only optimum and the single top-up witness.

    The endpoint optimum assumes that the first candidate executes at the high
    cap and terminates repay-only risk. This routine does not solve the enlarged
    policy class. Limited-liability values are used only for positive equity.
    """
    a_t = duration(probability)
    equity = collateral - debt
    wait_reward = BETA * min(debt, collateral / (1 + BETA))
    repay_reward = BETA * min(debt - budget, collateral / (1 + BETA))
    carry = CC * collateral * a_t
    wait = carry + probability * wait_reward
    repay = carry + fee + K * budget + probability * repay_reward
    wait_ll = carry + probability * min(equity, wait_reward)
    repay_ll = carry + fee + K * budget + probability * min(equity + budget, repay_reward)
    add_carry = CC * ((collateral + top_up) * a_t
        + (collateral + top_up - (1 + BETA) * GAMMA * debt) * (T - a_t))
    add = fee + K * top_up + probability * BETA * GAMMA * debt + add_carry
    add_ll = fee + K * top_up + probability * min(equity + top_up, BETA * GAMMA * debt) + add_carry
    lower = probability * BETA * min(debt - budget, collateral / (1 + BETA))
    upper = fee + K * budget + CC * T * (collateral + budget) + probability * BETA * GAMMA * debt
    return {'wait': wait, 'repay': repay, 'wait_ll': wait_ll, 'repay_ll': repay_ll,
        'add': add, 'add_ll': add_ll, 'pure': min(wait, repay),
        'pure_ll': min(wait_ll, repay_ll), 'exact_gap': min(wait, repay) - add,
        'll_gap': min(wait_ll, repay_ll) - add_ll,
        'uniform_actual_gap': lower - add, 'coarse_gap': lower - upper}


def root(function, lower, upper):
    if function(lower) * function(upper) > 0:
        raise ValueError('The root must be bracketed.')
    for _ in range(90):
        middle = (lower + upper) / 2
        if function(middle) > 0:
            upper = middle
        else:
            lower = middle
    return (lower + upper) / 2


def probability_threshold(xi, fee=G, z=V / D, debt=D):
    r_star = min(1 - xi, z / (1 + BETA))
    return (fee / debt + K * xi + CC * T * (z + xi)) / (BETA * (r_star - GAMMA))


def band_cost(sigma, epsilon):
    a = epsilon - sigma * sigma * T / 2
    delta = 0 if sigma == 0 else (min(1, 2 * math.exp(-a * a / (2 * sigma * sigma * T))) if a > 0 else 1)
    r_epsilon = min(D - UB, V * math.exp(-epsilon) / (1 + BETA))
    lower = (1 - delta) * PFAST * BETA * r_epsilon
    upper = G + K * U + CC * (V + U) * T + BETA * D * (GAMMA * PFAST + (1 - GAMMA * PFAST) * delta)
    return lower, upper, delta


def sigma_bound(epsilon, eta=ACCOUNT['exit_probability_bound']):
    q = math.log(2 / eta)
    return (math.sqrt(2 * (q + epsilon)) - math.sqrt(2 * q)) / math.sqrt(T)


def numerical_results():
    example = costs(PFAST)
    low_p = costs(1 / 8)
    epsilon = ACCOUNT['log_price_band']
    eta = ACCOUNT['exit_probability_bound']
    va, c, d_plus = V + U, (1 + BETA) * GAMMA * D, (1 - GAMMA) * D
    epsilon_max = math.log(L * va / (HC * D))
    g3_max = root(lambda e: d_plus - L * (va * math.exp(-e) - c * math.exp(2 * e)), 0, .1)
    lower, upper, delta = band_cost(ACCOUNT['annual_sigma'], epsilon)
    r_epsilon = min(D - UB, V * math.exp(-epsilon) / (1 + BETA))
    lower_uniform = (1 - eta) * PFAST * BETA * r_epsilon
    upper_uniform = G + K * U + CC * va * T + BETA * D * (GAMMA * PFAST + (1 - GAMMA * PFAST) * eta)
    c_bar = G / MD + K * (1 - L * ZMIN) + CC * T * (1 + (1 - L) * A)
    results = {
        'cash_principal_limit_usd': UB,
        'repay_debt_gate_limit_usd': D - MD,
        'repay_hf_lower_endpoint_usd': D - L * V / HC,
        'top_up_hf_lower_endpoint_usd': (HC - L * V / D) * D / L,
        'wait_cost_usd': example['wait'], 'repay_cost_usd': example['repay'],
        'wait_ll_cost_usd': example['wait_ll'], 'repay_ll_cost_usd': example['repay_ll'],
        'top_up_cost_usd': example['add'], 'incremental_value_lower_usd': example['exact_gap'],
        'll_value_lower_usd': example['ll_gap'],
        'p_0125_coarse_gap_usd': low_p['coarse_gap'],
        'p_0125_exact_gap_usd': low_p['exact_gap'],
        'p_exact_zero': root(lambda p: costs(p)['exact_gap'], 0, .35),
        'p_coarse_zero': root(lambda p: costs(p)['coarse_gap'], 0, .35),
        'z_min': ZMIN, 'z_max': A, 'debt_supremum_usd': MD * A / ZMIN,
        'uniform_c_upper': c_bar,
        'uniform_probability_sufficient_bound': c_bar / (BETA * (L * ZMIN - GAMMA)),
        'p_0277_uniform_margin': .277 * BETA * (L * ZMIN - GAMMA) - c_bar,
        'epsilon_supremum': epsilon_max, 'g3_epsilon_supremum': g3_max,
        'sigma_bound_selected_epsilon': sigma_bound(epsilon),
        'sigma_bound_max_epsilon': sigma_bound(epsilon_max),
        'band_lower_usd': lower, 'band_upper_usd': upper, 'band_exit_probability_upper': delta,
        'band_gap_usd': lower - upper, 'uniform_band_gap_usd': lower_uniform - upper_uniform,
    }
    return results
