"""Home-CBG sample alignment for the six POI category-proportion distributions."""

import numpy as np
import pandas as pd

from evaluation.evaluation_kl import KDE_GRID_POINTS, calculate_kl, kde_distribution
from evaluation.flows import category_matrix


CITY_INDEX = {'NYC': 0, 'Chicago': 1, 'Orlando': 2, 'NorfolkandVirginia_Beach': 3,
              'Norfolk&Virginia Beach': 3, 'Manhattan': 4}
N_DRAWS = 20


def raw_categories(frame, support, categories):
    six = category_matrix(frame, 'count', support, categories)
    totals = frame.groupby('home_cbg')['count'].sum().reindex(support, fill_value=0).to_numpy()
    counts = np.column_stack([six, totals - six.sum(axis=1)])
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('POI sampling requires nonnegative integer visit counts.')
    return counts.astype(np.int64)


def read_targets(path, support):
    tab = pd.read_csv(path, dtype={'home_cbg': str}, usecols=['home_cbg', 'target_count'])
    if tab.home_cbg.duplicated().any() or set(tab.home_cbg) != set(support):
        raise ValueError('Target file must cover each eligible home CBG exactly once.')
    t = pd.to_numeric(tab.set_index('home_cbg').target_count.reindex(support), errors='raise').to_numpy()
    if not np.isfinite(t).all() or (t < 0).any() or (t != np.floor(t)).any():
        raise ValueError('POI sample targets must be nonnegative integers.')
    return t.astype(np.int64)


def common_targets(real, simulations):
    target = real.sum(axis=1).copy()
    for counts in simulations:
        np.minimum(target, counts.sum(axis=1), out=target)
    return target


def draw_counts(counts, target, rng):
    """Sequential hypergeometric draws from each row, without replacement."""
    remaining = counts.sum(axis=1)
    wanted = target.copy()
    if (wanted > remaining).any() or (wanted < 0).any():
        raise ValueError('Draw size exceeds available visits.')
    drawn = np.empty_like(counts)
    for j, column in enumerate(counts[:, :-1].T):
        choose = (wanted > 0) & (wanted < remaining)
        selected = column * (wanted > 0)
        selected[choose] = rng.hypergeometric(column[choose], remaining[choose] - column[choose], wanted[choose])
        drawn[:, j] = selected
        wanted -= selected
        remaining -= column
    drawn[:, -1] = wanted
    return drawn


def draw_densities(counts, target, weights, seed_components):
    rng = np.random.default_rng(np.random.SeedSequence(seed_components))
    sample = draw_counts(counts, target, rng)[:, :-1]
    shares = np.divide(sample, target[:, None], out=np.zeros_like(sample, dtype=float), where=target[:, None] > 0)
    grid = np.linspace(0., 1., KDE_GRID_POINTS)
    return [kde_distribution(column, np.where(target > 0, weights, 0.), grid) for column in shares.T]


def sample_aligned_kl(real, simulations, empirical_weights, target, city_index, size=10):
    """One empirical draw shared across runs per replicate; one score per run."""
    if (target > real.sum(axis=1)).any():
        raise ValueError('A supplied target exceeds the available empirical visits.')
    prefix = [87, city_index, size]
    empirical = [draw_densities(real, target, empirical_weights, [*prefix, rep, 0]) for rep in range(N_DRAWS)]
    result = {}
    for seed, sim in simulations.items():
        t = np.minimum(target, sim.sum(axis=1))
        shortage = target - t
        scores = []
        for rep, reference in enumerate(empirical):
            candidate = draw_densities(sim, t, empirical_weights, [*prefix, seed, rep, 1])
            values = [calculate_kl(q, p) for p, q in zip(reference, candidate) if p.sum() > 0 and q.sum() > 0]
            scores.append(float(np.mean(values)) if values else float('nan'))
        result[seed] = (float(np.mean(scores)), dict(draws=N_DRAWS, short_cbgs=int((shortage > 0).sum()),
                        short_visits=int(shortage.sum()), sim_draw_visits=int(t.sum()),
                        positive_target_zero_sim_cbgs=int(((target > 0) & (t == 0)).sum()),
                        defined_draws=int(np.isfinite(scores).sum())))
    return result
