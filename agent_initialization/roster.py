"""Sample population-weighted synthetic residents from ACS and neighborhood context."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io

import numpy as np

from agent_initialization.allocation import population_allocation
from agent_initialization import marginals as ipf


HOME = "census_block_group"
PERSON = ("sex", "age_group", "race", "industry")
CONTEXT = ("City", "home_cbg_income", "home_cbg_edu", "home_cbg_population",
           "home_cbg_edu_original", "home_cbg_income_level", "income_level_imputed")
SEED = 1001
ID_BLOCK_SCALE = 50


def direct_indices(weights, count, block, seed=SEED):
    """Draw the requested prefix, sampling additional residents with replacement."""
    p = np.array(weights, dtype=float, copy=True)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or not p.sum() > 0:
        raise ValueError("Invalid demographic weights")
    if count < 1 or block < 1:
        raise ValueError("Resident count and ID block must be positive")
    p /= p.sum()
    rng = np.random.RandomState(seed)
    if block > np.count_nonzero(p):
        return rng.choice(len(p), size=count, replace=True, p=p)
    n_unique = min(count, block)
    extension_weights = p.copy() if count > block else None
    chosen = []
    seen = set()
    while len(chosen) < n_unique:
        proposals_left = block - len(chosen)
        cdf = p.cumsum()
        cdf /= cdf[-1]
        while proposals_left and len(chosen) < n_unique:
            n = min(proposals_left, n_unique - len(chosen))
            for candidate in cdf.searchsorted(rng.random_sample(n), side="right"):
                if candidate not in seen:
                    seen.add(candidate)
                    chosen.append(candidate)
            proposals_left -= n
        p[chosen] = 0
    if count > block:
        chosen.extend(rng.choice(len(p), size=count-block, replace=True, p=extension_weights))
    return np.asarray(chosen, dtype=np.intp)


def fit_joint(row, fallback):
    """Fit ACS marginals, using city marginals for unsupported cells."""
    values = (ipf.prepare_marginals(row)
              if row[ipf.ORIGINAL_SEX_AGE_FIELDS].sum() > 0 else fallback)
    if not ipf.validate_marginals(*values, row[HOME]):
        values = fallback
    dims = (["sex", "age_group"], ["race"], ["sex", "industry"])
    for margins in (values, fallback):
        fitted = ipf.simple_ipf(ipf.create_initial_distribution(),
                                [dict(dims=d, df=m) for d, m in zip(dims, margins)])
        total = fitted["count"].sum()
        if np.isfinite(total) and total > 1e-6:
            return fitted, fitted["count"].to_numpy(dtype=float) / total
    raise ValueError(f"IPF failed for {row[HOME]}")


def _rows(task):
    row, home_context, offset, count, block, extra_start, stride, fallback = task
    with redirect_stdout(io.StringIO()):
        joint, weights = fit_joint(row, fallback)
    indices = direct_indices(weights, count, block)
    demographics = joint.iloc[indices][list(PERSON)].to_dict("records")
    metadata = {k: home_context[k] for k in CONTEXT if k != "home_cbg_edu_original" or k in home_context}
    metadata["income_level_source"] = ("city_valid_cbg_distribution_seed42"
                                       if metadata["income_level_imputed"] else "city_income_tertiles")
    return [{"id": str(offset + i if i < block else extra_start + (i-block)*stride),
             **person, "CBG": row[HOME], **metadata}
            for i, person in enumerate(demographics)]


def generate(census, context, size, workers=1):
    if type(size) is not int or size < 1 or type(workers) is not int or workers < 1:
        raise ValueError("Size and worker count must be positive integers.")
    homes = {c[HOME]: c for c in context}
    census = census.sort_values(HOME)
    if len(homes) != len(context) or census[HOME].duplicated().any() or set(census[HOME]) != set(homes):
        raise ValueError("ACS and context must cover identical, unique CBGs.")
    populations = {h: float(c["home_cbg_population"]) for h, c in homes.items()}
    target = population_allocation(populations, size * len(homes))
    blocks = (target if size == ID_BLOCK_SCALE else
              population_allocation(populations, ID_BLOCK_SCALE * len(homes)))
    with redirect_stdout(io.StringIO()):
        fallback = ipf.compute_overall_marginals(census)

    def tasks():
        offset = 0
        # Larger quotas use a separate ID range interleaved by CBG.
        extension = sum(blocks.values())
        for home_index, (_, row) in enumerate(census.iterrows()):
            h = row[HOME]
            yield row, homes[h], offset, target[h], blocks[h], extension + home_index, len(homes), fallback
            offset += blocks[h]

    if workers == 1:
        for chunk in map(_rows, tasks()):
            yield from chunk
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(_rows, tasks(), chunksize=24):
                yield from chunk
