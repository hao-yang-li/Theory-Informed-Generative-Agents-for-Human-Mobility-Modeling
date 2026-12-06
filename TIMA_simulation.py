"""Simulate TIMA visits from saved behavioral priors. No model access is needed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import glob
import json
import math
import multiprocessing
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import yaml

from agent_initialization.demographics import income_level
from mobility_engine import Policy, POIIndex, Traveller, simulate_agent
from query_behavior_priors import get_agent_type_key, parameters_from_record
from situational_context import POI_CATEGORIES, configure_context, filter_context_profiles


NAICS_GROUP = {42: 0, 44: 0, 45: 0, 48: 0, 49: 0, 61: 2, 62: 3, 71: 4, 72: 5}


def load_config(path='config.yaml'):
    with open(path, encoding='utf-8') as f:
        return configure_context(yaml.safe_load(f))


def _json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be a finite positive number.')
    return float(value)


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return value


def simulation_seeds(config):
    sim = config['simulation']
    if 'seeds' in sim and 'seed' in sim:
        raise ValueError('Specify either simulation.seed or simulation.seeds, not both.')
    values = sim.get('seeds', [sim.get('seed', 1001)])
    if not isinstance(values, list) or not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError('Use a nonnegative integer seed or a nonempty list of nonnegative seeds.')
    if len(set(values)) != len(values):
        raise ValueError('Duplicate simulation seeds would overwrite the same trajectory.')
    return tuple(values)


def trajectory_path(config, seed):
    paths = config['paths']
    parent = Path(paths['output_dir'])
    if 'seeds' in config['simulation']:
        parent /= f'seed_{seed}'
    filename = paths['output_filename']
    if not filename or Path(filename).name != filename or filename in ('.', '..'):
        raise ValueError('paths.output_filename must be a filename within paths.output_dir.')
    return parent / filename


def resolve_alpha(setting, parameters, event=False):
    if setting == 'profile':
        base = 2.0 if event else _positive(parameters.get('alpha'), 'Profile alpha')
    elif setting == 'default':
        base = 2.0
    else:
        base = _positive(setting, 'simulation.alpha')
    if not event:
        return base
    # Event factors are elicited relative to the typical resident rather than a personal exponent.
    return _positive(base * _positive(parameters.get('alpha_multiplier'), 'Event alpha_multiplier'),
                     'Effective event alpha')


def load_policies(path, keys, setting, event=False):
    policies = {}
    for row in _json(path):
        key = tuple(row['agent_type_key'])
        if key not in keys:
            continue
        if key in policies:
            raise ValueError(f'Duplicate behavioral prior for profile type {key!r} in {path}')
        try:
            values = parameters_from_record(row)
            alpha = resolve_alpha(setting, values, event)
            scores = tuple(values['scores'])
            if not any(x > 0 for x in scores):
                raise ValueError('At least one category score must be positive.')
            affinity = values['cbg_preferences']
            policies[key] = Policy(scores, tuple(values['probs']), tuple(sorted(affinity['income'].items())),
                                   tuple(sorted(affinity['race'].items())), alpha)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f'Invalid prior for profile type {key!r}: {e}') from e
    missing = keys - policies.keys()
    if missing:
        raise ValueError(f'{path}: missing priors for {len(missing)} types; first: {min(missing)!r}')
    return policies


def _cbg(value):
    return str(value).strip().removesuffix('.0')


def _coord(row):
    lat, lon = float(row['latitude']), float(row['longitude'])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError('Latitude or longitude outside geographic bounds.')
    return lat, lon


def _rows(path, required, id_field=False):
    with open(path, encoding='utf-8-sig', newline='') as handle:
        rows = csv.DictReader(handle)
        fields = rows.fieldnames or []
        missing = set(required) - set(fields)
        source = next((name for name in ('poi_id', 'safegraph_place_id') if name in fields), None)
        if missing or (id_field and source is None):
            raise ValueError(f'{path}: missing CSV fields {sorted(missing)}'
                             + ('; expected poi_id or safegraph_place_id' if id_field and not source else ''))
        for row in rows:
            if id_field:
                row['poi_id'] = row[source].strip()
            yield row


def load_poi_index(paths, allowed, attributes):
    poi_cbg = {}
    for row in _rows(paths['weekly_patterns'], ('poi_cbg',), id_field=True):
        cbg = _cbg(row['poi_cbg'])
        if row['poi_id'] and cbg:
            poi_cbg[row['poi_id']] = cbg
    files = sorted(glob.glob(str(paths['poi_data_pattern'])))
    if not files:
        raise FileNotFoundError(f"No core POI file matches {paths['poi_data_pattern']!r}")
    pois = {}
    for path in files:
        for row in _rows(path, ('latitude', 'longitude', 'naics_code'), id_field=True):
            pid = row['poi_id']
            cbg = poi_cbg.get(pid)
            if cbg not in allowed:
                continue
            try:
                lat, lon = _coord(row)
            except (TypeError, ValueError):
                continue
            try:
                group = NAICS_GROUP.get(int(str(int(float(row['naics_code'])))[:2]), 1)
            except (TypeError, ValueError, OverflowError):
                group = 1
            pois[pid] = (lat, lon, group, cbg)
    if not pois:
        raise ValueError('No eligible POIs after joining core POIs, weekly patterns, and CBGs.')
    return POIIndex(pois, attributes, POI_CATEGORIES)


def load_inputs(config):
    paths = config['paths']
    ctx = config.get('_context')
    all_profiles = _json(paths['agent_profiles'])
    profiles = filter_context_profiles(all_profiles, 'CBG', config)
    if not profiles:
        raise ValueError('No agents match the configured origin scope.')
    if len({str(p['id']) for p in profiles}) != len(profiles):
        raise ValueError('Agent IDs must be unique within the simulated population.')
    keys = {get_agent_type_key(p) for p in profiles}
    homes = {_cbg(p['CBG']) for p in profiles}
    setting = config['simulation'].get('alpha', 'default')
    window = None
    if ctx:
        policy_file = Path(paths['policy_functions'])
        if _json(policy_file.parent / 'context.json') != ctx:
            raise ValueError('Behavioral priors do not match the configured context.')
        window = ctx.get('event_steps_0_based')
        if window is not None and (not isinstance(window, (list, tuple)) or len(window) != 2 or
                                   any(type(x) is not int for x in window) or
                                   not 0 <= window[0] <= window[1] < config['simulation'].get('num_steps', 50)):
            raise ValueError('Event visit window must fall inside the simulated horizon.')
        mode = ctx.get('event_mode', 'continuous')
        if mode not in ('continuous', 'whole_week', 'splice') or (mode == 'splice' and window is None) or (
                mode == 'whole_week' and window is not None):
            raise ValueError('Use a visit window for splice, or omit the window for whole_week.')
        event = load_policies(policy_file, keys, setting, event=True)
        regular = (load_policies(paths['regular_policy_functions'], keys, setting)
                   if window is not None or setting == 'profile' else event)
    else:
        regular = load_policies(paths['policy_functions'], keys, setting)
        event = {}
    policies = {k: (regular[k], event.get(k)) for k in keys}
    centroids = {}
    for row in _rows(paths['cbg_geo_data'], ('census_block_group', 'latitude', 'longitude')):
        cbg = _cbg(row['census_block_group'])
        if cbg in homes:
            centroids[cbg] = _coord(row)
    if homes - centroids.keys():
        raise ValueError(f'Missing centroid for home CBG {min(homes-centroids.keys())}.')
    agents = [Traveller(p['id'], _cbg(p['CBG']), centroids[_cbg(p['CBG'])], get_agent_type_key(p))
              for p in profiles]
    cbgs = _json(paths['cbg_profiles'])
    if ctx and ctx.get('destination_scope', 'origin') == 'city':
        allowed = {_cbg(p['census_block_group']) for p in cbgs}
    else:
        allowed = homes
    attributes = {}
    for p in cbgs:
        cbg = _cbg(p['census_block_group'])
        if cbg in allowed:
            race = p.get('race_distribution', {})
            attributes[cbg] = income_level(p), (max(race, key=race.get) if race else 'Other')
    return agents, load_poi_index(paths, allowed, attributes), policies, window


def _write_chunk(inputs, task):
    table, policies, city, radius, steps, window, mode = inputs
    agents, seed, output = task
    with open(output, 'w', encoding='utf-8', newline='\n') as f:
        for agent in agents:
            for record in simulate_agent(agent, table, policies, seed, city, radius, steps, window, mode):
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    return output


def _init_worker(inputs):
    global _worker_inputs
    _worker_inputs = inputs


def _worker(task):
    return _write_chunk(_worker_inputs, task)


def run(config):
    sim = config['simulation']
    seeds = simulation_seeds(config)
    workers = _positive_int(sim.get('num_workers', 1), 'simulation.num_workers')
    steps = _positive_int(sim.get('num_steps', 50), 'simulation.num_steps')
    radius = _positive(sim['d_max_km'], 'simulation.d_max_km')
    agents, table, policies, window = load_inputs(config)
    mode = config.get('_context', {}).get('event_mode', 'continuous')
    inputs = table, policies, sim['city_name'], radius, steps, window, mode
    workers = min(workers, len(agents))
    chunk_size = (len(agents) + workers - 1) // workers
    pool = (ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                                initializer=_init_worker, initargs=(inputs,)) if workers > 1 else None)
    results = []
    try:
        for seed in seeds:
            path = trajectory_path(config, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                folder = Path(tmp)
                tasks = [(agents[i:i+chunk_size], seed, folder / f'{i}.jsonl')
                         for i in range(0, len(agents), chunk_size)]
                chunks = pool.map(_worker, tasks) if pool else (_write_chunk(inputs, t) for t in tasks)
                merged = folder / 'trajectories'
                with merged.open('wb') as dst:
                    for chunk in chunks:
                        with chunk.open('rb') as src:
                            shutil.copyfileobj(src, dst)
                merged.replace(path)
            print(f'Seed {seed}: {len(agents):,} agents × {steps} visits → {path}', flush=True)
            results.append(path)
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml', help='YAML configuration path')
    run(load_config(parser.parse_args().config))
