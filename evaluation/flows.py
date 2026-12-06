"""Eligible visits, empirical expansion, and origin-matched evaluation weights."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


def eligible_scales(profiles, devices, sampling_threshold):
    if devices is None:
        raise ValueError("Set paths.home_panel_summary to the evaluation week's home panel.")
    scale = {}
    for home, row in profiles.items():
        pop, n = row.get('home_cbg_population'), devices.get(home)
        if pd.isna(pop) or pd.isna(n):
            continue
        pop, n = float(pop), float(n)
        if np.isfinite([pop, n]).all() and pop > 0 and n > 0 and n/pop >= sampling_threshold:
            scale[home] = pop / n
    return scale


def eligible_visits(frame, scale, max_km):
    rows = frame.loc[frame.home_cbg.isin(scale) & frame.poi_cbg.isin(scale)
                     & frame.dist_km.between(0, max_km)].copy()
    counts = rows['count'].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('Eligible empirical and simulated counts must be nonnegative integers.')
    rows['count'] = counts.astype(np.int64)
    return rows.loc[counts > 0].copy()


def matched_tables(real, sim, scale, max_km):
    real, sim = (eligible_visits(frame, scale, max_km) for frame in (real, sim))
    real['weight'] = real['count'] * real.home_cbg.map(scale)
    support = sorted(scale)
    empirical = real.groupby('home_cbg').weight.sum().reindex(support, fill_value=0.)
    raw = sim.groupby('home_cbg')['count'].sum().reindex(support, fill_value=0)
    if empirical.sum() <= 0:
        raise ValueError('No positive empirical visit weight after applying the eligible CBG and distance filters.')
    # Within each origin the initial simulation expansion is constant and cancels.
    unit_weight = empirical.div(raw.where(raw > 0)).fillna(0.)
    sim['weight'] = sim['count'] * sim.home_cbg.map(unit_weight)
    unmatched = (empirical > 0) & (raw == 0)
    coverage = dict(eligible_home_cbgs=len(support),
                    empirical_zero_visit_cbgs=int((empirical == 0).sum()),
                    empirical_zero_with_simulated_visits_cbgs=int(((empirical == 0) & (raw > 0)).sum()),
                    empirical_positive_sim_zero_cbgs=int(unmatched.sum()),
                    empirical_unmatched_visit_share=float(empirical[unmatched].sum() / empirical.sum()))
    return real, sim, coverage


def visitation_density_mse(real, sim, support):
    """Destination counts on the same CBGs, log1p and maximum-normalized per source."""
    vectors = []
    for frame in (real, sim):
        v = np.log1p(frame.groupby('poi_cbg').weight.sum().reindex(support, fill_value=0.).to_numpy(dtype=float))
        if len(v) and v.max() > 0:
            v = v / v.max()
        vectors.append(v)
    return float(np.mean((vectors[0] - vectors[1])**2)) if len(support) else float('nan')


def category_matrix(frame, column, support, categories):
    grouped = frame.groupby(['home_cbg', 'category'])[column].sum().unstack(fill_value=0)
    return grouped.reindex(index=support, columns=categories, fill_value=0).to_numpy()


def paired_category_js(real, sim, support, categories):
    """Mean of base-2 JS divergences over paired six-category home distributions."""
    r, s = (category_matrix(frame, 'weight', support, categories) for frame in (real, sim))
    rw, sw = r.sum(axis=1), s.sum(axis=1)
    valid = (rw > 0) & (sw > 0)
    if not valid.any():
        return float('nan')
    scores = [jensenshannon(a, b, base=2.)**2 for a, b in zip(r[valid], s[valid])]
    return float(np.average(scores, weights=rw[valid]))


def home_cbg_visit_share(frame):
    total = frame.weight.sum()
    return float(frame.loc[frame.home_cbg == frame.poi_cbg, 'weight'].sum() / total) if total > 0 else float('nan')
