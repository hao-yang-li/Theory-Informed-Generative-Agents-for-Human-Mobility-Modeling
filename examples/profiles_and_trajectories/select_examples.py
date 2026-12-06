"""Replay the profile draw and rank complete trajectories of a profile type."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PROFILE_SEED = 1795395262973  # Recorded timestamp used in the analysis: 2026-11-22 19:54:22.973 EST, in Unix milliseconds.


def affinity_vector(profile):
    weights = profile["affinity"]
    return ([weights["income"][k] for k in ("High", "Medium", "Low")]
            + [weights["race"][k] for k in ("White", "Black", "Other")])


def select_profiles(manifest, profiles):
    rng = np.random.Generator(np.random.PCG64(PROFILE_SEED))
    by_id = {p["type_id"]: p for p in profiles}
    chosen = []
    for cell in manifest["profile_candidate_lists"]:
        ids = cell["candidates"]
        row = by_id[ids[int(rng.integers(len(ids)))]]
        if row["slot"] != cell["slot"]:
            raise ValueError("Selected profile does not match its slot.")
        chosen.append(row)
    examples = []
    for race in ("White", "Black", "Other"):
        group = [p for p in chosen if p["race"] == race]
        v = np.asarray([affinity_vector(p) for p in group])
        center = np.average(v, axis=0, weights=[p["nyc_residents"] for p in group])
        distances = np.linalg.norm(v - center, axis=1)
        nearest = sorted(range(len(group)), key=lambda i: (distances[i], group[i]["type_id"]))[:5]
        examples.append(group[nearest[int(rng.integers(len(nearest)))]])
    return chosen, examples


def representative_trajectory(candidates):
    """Return index in one type's candidate list (each trajectory has 50 visits)."""
    shares = np.asarray([r["category_shares"] for r in candidates], dtype=float)
    home = np.asarray([r["home_share"] for r in candidates], dtype=float)
    legs = np.sort(np.asarray([r["legs_km"] for r in candidates], dtype=float), axis=1)
    if shares.shape != (len(home), 6) or legs.shape != (len(home), 49):
        raise ValueError("Each row needs six category shares and 49 consecutive trip lengths.")
    js = np.array([jensenshannon(p, shares.mean(axis=0)) ** 2 for p in shares])
    gaps = np.abs(legs - np.median(legs, axis=0)).mean(axis=1)
    ranks = sum(rankdata(m, method="min") for m in (js, np.abs(home - home.mean()), gaps))
    return min(range(len(home)), key=lambda i: (ranks[i], js[i], int(candidates[i]["seed"]),
                                                 int(candidates[i]["agent_id"])))


if __name__ == "__main__":
    manifest = json.loads((HERE / "profile_candidates.json").read_text())
    profiles = json.loads((HERE / "profiles_27.json").read_text())
    chosen, examples = select_profiles(manifest, profiles)
    for p in chosen:
        print(p["slot"], p["type_id"], p["simulation_seed"], p["agent_id"])
    print("Affinity examples:", ", ".join(p["slot"] for p in examples))
