"""Indexed category-first exploration and frequency-proportional return."""
from bisect import bisect_right
from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import math
import random

import numpy as np


BAND_STARTS = (1, 5, 10, 15, 20, 25)


@dataclass(frozen=True)
class Policy:
    scores: tuple
    probs: tuple
    income: tuple
    race: tuple
    alpha: float


@dataclass(frozen=True)
class Traveller:
    id: object
    home: str
    location: tuple
    type_key: tuple


def stable_agent_seed(master_seed, city, agent_id):
    if city == 'NorfolkandVirginia_Beach':
        city = 'Norfolk&Virginia Beach'
    payload = f'{master_seed}\0TIMA\0{city}\0{agent_id}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')


def exploration_probability(distinct, curve):
    return 1.0 if distinct == 0 else curve[bisect_right(BAND_STARTS, distinct) - 1]


def gravity_probabilities(distance, affinity, alpha):
    """Normalize affinity / max(0.01, distance in km)**alpha in POI order."""
    if not np.any(affinity):
        return None
    safe = np.maximum(0.01, distance)
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        gravity = affinity / np.power(safe, alpha)
        total = np.cumsum(gravity, dtype=np.float64)[-1]
        if np.isfinite(total) and total > 0:
            return gravity / total
        # A common distance factor cancels; center on the nearest positive-weight POI.
        live = affinity > 0
        reference = np.log(safe[live]).min()
        log_g = np.log(affinity[live]) - alpha * (np.log(safe[live]) - reference)
        gravity = np.zeros_like(safe)
        gravity[live] = np.exp(log_g - log_g.max())
        return gravity / gravity.sum()


class POIIndex:
    def __init__(self, pois, attributes, categories):
        self.categories = tuple(categories)
        self.ids = tuple(pois)
        rows = list(pois.values())
        self.lat, self.lon = np.array([(r[0], r[1]) for r in rows], dtype=float).T
        self.rad_lat, self.rad_lon = np.radians(self.lat), np.radians(self.lon)
        self.cos_lat = np.cos(self.rad_lat)
        self.cat = np.asarray([r[2] for r in rows], dtype=np.intp)
        self.by_category = tuple(np.flatnonzero(self.cat == k) for k in range(len(categories)))
        self.cbg = tuple(r[3] for r in rows)
        cbgs = tuple(dict.fromkeys(self.cbg))
        offsets = {v: i for i, v in enumerate(cbgs)}
        self.cbg_index = np.asarray([offsets[c] for c in self.cbg], dtype=np.intp)
        self.labels = tuple(attributes.get(c, (None, None)) for c in cbgs)
        self._weights = OrderedDict()
        self._limit = max(1, (24 * 2**20) // (8 * len(rows)))

    def distances(self, lat, lon):
        lat, lon = math.radians(lat), math.radians(lon)
        a = (np.sin((self.rad_lat - lat) / 2)**2 +
             np.cos(lat) * self.cos_lat * np.sin((self.rad_lon - lon) / 2)**2)
        return 6371.0 * (2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))

    def affinity(self, policy):
        key = policy.income, policy.race
        if key not in self._weights:
            income, race = dict(policy.income), dict(policy.race)
            by_cbg = np.array([income.get(i, 1.) * race.get(r, 1.) for i, r in self.labels])
            self._weights[key] = by_cbg[self.cbg_index]
            if len(self._weights) > self._limit:
                self._weights.popitem(last=False)
        self._weights.move_to_end(key)
        return self._weights[key]


def leg_distance(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = (math.sin((lat2-lat1) / 2)**2 +
         math.cos(lat1) * math.cos(lat2) * math.sin((lon2-lon1) / 2)**2)
    return 6371.0 * (2 * math.asin(math.sqrt(min(1.0, a))))


def _history(traveller, table, regular, event, seed, city, radius, visits, event_window):
    agent_seed = stable_agent_seed(seed, city, traveller.id)
    rng = random.Random(agent_seed)
    draws = np.random.RandomState(agent_seed % 2**32)
    lat, lon = traveller.location
    counts = Counter()
    available = np.ones(len(table.ids), dtype=bool)
    for step in range(visits):
        active = event is not None and (event_window is None or event_window[0] <= step <= event_window[1])
        policy = event if active else regular
        p = exploration_probability(len(counts), policy.probs)
        weights = distance = feasible = None
        attempts = 0
        while True:
            attempts += 1
            explore = rng.random() < p
            if explore and distance is None:
                distance = table.distances(lat, lon)
                nearby = np.bincount(table.cat[distance <= radius], minlength=len(table.categories))
                weights = np.asarray(policy.scores) * np.maximum(nearby, .1)
                weights = weights / sum(weights)
            if explore:
                category = draws.choice(len(weights), p=weights)
                positions = table.by_category[category]
                new = positions[available[positions]]
                if len(new):
                    g = gravity_probabilities(distance[new], table.affinity(policy)[new], policy.alpha)
                    target = int(rng.choice(new) if g is None else draws.choice(new, p=g))
                    break
                if feasible is None:
                    feasible = np.array([np.any(available[v]) for v in table.by_category])
                    if p == 1 and not np.any(weights[feasible] > 0):
                        raise ValueError(f'Agent {traveller.id!r}, visit {step+1}: policy requires '
                                         'exploration but no eligible unvisited POI remains.')
                if attempts == 32:
                    # Condition on a successful proposal when most categories are exhausted.
                    # The accepted explore/return odds are p * eligible mass : (1 - p).
                    eligible = weights * feasible
                    mass = sum(eligible)
                    acceptance = p * mass + (1 - p)
                    if mass:
                        weights = eligible / mass
                    p = p * mass / acceptance
                continue
            places = list(counts)
            frequencies = np.fromiter(counts.values(), dtype=float, count=len(places))
            target = int(draws.choice(places, p=frequencies / frequencies.sum()))
            break
        new_lat, new_lon = table.lat[target], table.lon[target]
        yield dict(agent_id=traveller.id, home_cbg=traveller.home, time_step=step+1,
                   poi_id=table.ids[target], poi_cbg=table.cbg[target],
                   category=table.categories[table.cat[target]], action='explore' if explore else 'return',
                   dist_km=round(leg_distance(lat, lon, new_lat, new_lon), 4))
        counts[target] += 1
        available[target] = False
        lat, lon = new_lat, new_lon


def simulate_agent(traveller, table, policies, seed, city, radius, visits, event_window=None,
                   event_mode='continuous'):
    """Stream one continuous history or splice records from two same-seed histories."""
    regular, event = policies[traveller.type_key]
    if event_mode != 'splice':
        yield from _history(traveller, table, regular, event, seed, city, radius, visits, event_window)
        return
    first, last = event_window
    base = _history(traveller, table, regular, None, seed, city, radius, visits, None)
    shock = _history(traveller, table, event, None, seed, city, radius, last+1, None)
    # Each record retains the action and leg distance of its own uninterrupted history.
    for i, regular_record in enumerate(base):
        event_record = next(shock) if i <= last else None
        yield event_record if first <= i <= last else regular_record
