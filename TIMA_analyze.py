
import os
import json
import warnings
import argparse
from collections import Counter
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
from math import radians, cos, sin, asin, sqrt
from scipy.stats import t as student_t
from agent_initialization.demographics import income_level
from evaluation.evaluation_laws import rank_frequency_rmse
from evaluation.evaluation_segregation import income_rank_correlation
from evaluation.evaluation_kl import MAX_DISTANCE_KM, RevisedKLMetrics
from evaluation.flows import eligible_scales, eligible_visits, home_cbg_visit_share, paired_category_js, visitation_density_mse
from evaluation.poi_sampling import CITY_INDEX, raw_categories, read_targets, common_targets, sample_aligned_kl
from evaluation.evaluation_segregation import experienced_segregation

# ==============================================================================
# 1. Constants & Utils
# ==============================================================================

POI_CATEGORIES = [
    'Wholesale & Retail Trade, Transportation and Warehousing',  # 0
    'Others',  # 1
    'Educational Services',  # 2
    'Health Care and Social Assistance',  # 3
    'Arts, Entertainment, and Recreation',  # 4
    'Accommodation and Food Services'  # 5
]

# Mapping based on first 2 digits of NAICS code
NAICS_TO_CATEGORY_MAP = {
    42: POI_CATEGORIES[0], 44: POI_CATEGORIES[0], 45: POI_CATEGORIES[0],
    48: POI_CATEGORIES[0], 49: POI_CATEGORIES[0],
    61: POI_CATEGORIES[2],
    62: POI_CATEGORIES[3],
    71: POI_CATEGORIES[4],
    72: POI_CATEGORIES[5]
}

VISIT_COLUMNS = ['home_cbg', 'poi_cbg', 'poi_id', 'category', 'count', 'dist_km']


def load_config(config_path="config.yaml"):
    from situational_context import configure_context
    with open(config_path, "r", encoding="utf-8") as f:
        return configure_context(yaml.safe_load(f))


def get_tract_id(cbg_series):
    return cbg_series.astype(str).str.slice(0, 11)


def haversine(lat1, lon1, lat2, lon2):
    if isinstance(lat1, pd.Series):
        mask = lat1.notna() & lat2.notna()
        d = np.zeros(len(lat1))
        d[:] = np.nan
        if mask.sum() == 0: return d

        R = 6371.0
        phi1, phi2 = np.radians(lat1[mask].astype(float)), np.radians(lat2[mask].astype(float))
        dphi = phi2 - phi1
        dlambda = np.radians(lon2[mask].astype(float) - lon1[mask].astype(float))
        a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
        d[mask] = 2 * R * np.arcsin(np.sqrt(a))
        return d
    else:
        # Scalar version
        if any(x is None or np.isnan(x) for x in [lat1, lon1, lat2, lon2]): return np.nan
        R = 6371.0
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        return 2 * R * asin(sqrt(a))




# ==============================================================================
# 3. Data Processing
# ==============================================================================

class DataProcessor:
    def __init__(self, config):
        self.paths = config['paths']
        from situational_context import context_cbg_prefix
        self.cbg_prefix = context_cbg_prefix(config)
        self.destination_prefix = ('' if config.get('_context', {}).get('destination_scope') == 'city'
                                   else self.cbg_prefix)
        self.cbg_centroids = {}
        self.poi_coords = {}
        self.poi_categories = {}
        self.evaluation = config.get('evaluation', {})
        self.devices = None

    def load_metadata(self):
        print(">>> Loading geographic and POI metadata...")
        # 2. Geo Data
        df_geo = pd.read_csv(self.paths['cbg_geo_data'], dtype={'CBG Code': str, 'census_block_group': str})
        df_geo = df_geo.rename(columns={'census_block_group': 'CBG Code',
                                        'latitude': 'Latitude', 'longitude': 'Longitude'})
        if 'Year' in df_geo:
            df_geo = df_geo[df_geo['Year'] == self.evaluation.get('year', 2019)]
        df_geo = df_geo.drop_duplicates('CBG Code')
        if self.destination_prefix:
            df_geo = df_geo[df_geo['CBG Code'].str.startswith(self.destination_prefix, na=False)]
        for _, row in df_geo.iterrows():
            cbg = row['CBG Code']
            # Simple fallback for Centroid WKT or Lat/Lon cols
            if 'Latitude' in row and 'Longitude' in row:
                self.cbg_centroids[cbg] = (float(row['Latitude']), float(row['Longitude']))
            elif 'Centroid' in row:
                parts = row['Centroid'].replace("POINT (", "").replace(")", "").split()
                self.cbg_centroids[cbg] = (float(parts[1]), float(parts[0]))

        # 3. POI Data (Core POI)
        df_poi = pd.read_csv(self.paths['poi_data_pattern'], dtype={'safegraph_place_id': str, 'poi_id': str})
        if 'safegraph_place_id' not in df_poi:
            df_poi = df_poi.rename(columns={'poi_id': 'safegraph_place_id'})
        df_poi = df_poi.drop_duplicates('safegraph_place_id')
        for _, row in df_poi.iterrows():
            pid = row['safegraph_place_id']
            self.poi_coords[pid] = (float(row['latitude']), float(row['longitude']))

            # NAICS Mapping Logic
            naics_str = str(row.get('naics_code', ''))
            if len(naics_str) >= 2 and naics_str[:2].isdigit():
                prefix = int(naics_str[:2])
                self.poi_categories[pid] = NAICS_TO_CATEGORY_MAP.get(prefix, 'Others')
            else:
                self.poi_categories[pid] = 'Others'

        panel_path = self.paths.get('home_panel_summary')
        if panel_path:
            panel = pd.read_csv(panel_path, dtype={'census_block_group': str},
                                usecols=['census_block_group', 'number_devices_residing'])
            self.devices = panel.drop_duplicates('census_block_group').set_index(
                'census_block_group')['number_devices_residing'].to_dict()

    def process_real_data(self):
        print(">>> Processing Real Data...")
        df_raw = pd.read_csv(self.paths['weekly_patterns'], dtype={'safegraph_place_id': str, 'poi_id': str, 'poi_cbg': str})
        if 'safegraph_place_id' not in df_raw:
            df_raw = df_raw.rename(columns={'poi_id': 'safegraph_place_id'})
        self.poi_to_cbg = df_raw.dropna(subset=['poi_cbg']).drop_duplicates(
            'safegraph_place_id').set_index('safegraph_place_id')['poi_cbg'].to_dict()
        records = []

        for _, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Expanding Visits"):
            pid = row['safegraph_place_id']
            # Fallback if POI category not in Core file (use 'Others')
            cat = self.poi_categories.get(pid, 'Others')
            poi_cbg = str(row['poi_cbg'])
            if self.destination_prefix and not poi_cbg.startswith(self.destination_prefix):
                continue

            # Get POI Coords
            if pid in self.poi_coords:
                p_lat, p_lon = self.poi_coords[pid]
            else:
                continue  # Skip POIs with unavailable coordinates.

            if pd.isna(row['visitor_home_cbgs']):
                continue
            visits = json.loads(row['visitor_home_cbgs'])
            for home_cbg, cnt in visits.items():
                if home_cbg in self.cbg_centroids and home_cbg.startswith(self.cbg_prefix):
                    dist = haversine(*self.cbg_centroids[home_cbg], p_lat, p_lon)
                    records.append((home_cbg, poi_cbg, pid, cat, cnt, dist))
        return pd.DataFrame(records, columns=VISIT_COLUMNS)

    def process_sim_data(self, sim_path, agents=None):
        """Count movements by origin, observed POI and category before scoring."""
        agents = self.agent_map if agents is None else agents
        counts = Counter()
        with movement_stream(sim_path) as stream:
            for i, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    home, pid, agent = str(row['home_cbg']), str(row['poi_id']), str(row['agent_id'])
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f'Invalid movement at {sim_path}:{i}') from exc
                if self.cbg_prefix and not home.startswith(self.cbg_prefix):
                    continue
                if agent not in agents or home != str(agents[agent]['CBG']):
                    raise ValueError(f'Movement does not match supplied agent roster at {sim_path}:{i}')
                destination = home if pid == 'Home' else self.poi_to_cbg.get(pid)
                if destination is None or (pid != 'Home' and pid not in self.poi_coords):
                    continue
                category = row.get('category') or row.get('poi_category')
                if category not in POI_CATEGORIES:
                    category = self.poi_categories.get(pid, 'Others')
                counts[home, destination, pid, category] += 1
        records = []
        for (h, d, p, cat), n in counts.items():
            distance = (0. if p == 'Home' else haversine(*self.cbg_centroids[h], *self.poi_coords[p])
                        if h in self.cbg_centroids else np.nan)
            records.append((h, d, p, cat, n, distance))
        return pd.DataFrame(records, columns=VISIT_COLUMNS)

    def load_profiles(self):
        print(">>> Loading Profiles...")
        # Sim Agents
        self.agent_map = load_agents(self.paths['agent_profiles'])

        # Real CBGs
        with open(self.paths['cbg_profiles'], 'r') as f:
            raw = json.load(f)
            self.cbg_map = {str(c['census_block_group']): c for c in (raw if isinstance(raw, list) else raw.values())}

        if self.cbg_prefix:
            self.agent_map = {k: p for k, p in self.agent_map.items() if str(p['CBG']).startswith(self.cbg_prefix)}
        if self.destination_prefix:
            self.cbg_map = {k: p for k, p in self.cbg_map.items() if k.startswith(self.destination_prefix)}
        return self.agent_map, self.cbg_map


# ==============================================================================
# 4. Evaluator
# ==============================================================================

def load_agents(path):
    with open(path, encoding='utf-8') as handle:
        raw = json.load(handle)
    return {str(a['id']): a for a in (raw if isinstance(raw, list) else raw.values())}


def movement_stream(path):
    suffix = Path(path).suffix.lower()
    if suffix == '.gz':
        import gzip
        return gzip.open(path, 'rt', encoding='utf-8')
    if suffix == '.zst':
        try:
            import zstandard
        except ImportError as exc:
            raise ImportError('Install zstandard or decompress the trajectory to JSONL.') from exc
        return zstandard.open(path, 'rt', encoding='utf-8')
    return open(path, 'r', encoding='utf-8')


def returner_fraction(frame, cbg_coords, poi_coords, k_values):
    profiles = []
    for cbg, group in frame.groupby('home_cbg', sort=False):
        home = cbg_coords.get(str(cbg))
        if home is None:
            continue
        visits = []
        for pid, count in group.groupby('poi_id', sort=False)['count'].sum().items():
            point = poi_coords.get(str(pid))
            if point is None or not np.all(np.isfinite(point)) or count <= 0:
                continue
            distance = haversine(*home, *point)
            if not np.isfinite(distance) or distance > 500:
                continue
            visits.append((point, float(count)))
        if not visits:
            continue

        def weighted_radius(subset):
            total = sum(count for _, count in subset)
            latitude = sum(point[0] * count for point, count in subset) / total
            longitude = sum(point[1] * count for point, count in subset) / total
            return sqrt(sum(haversine(latitude, longitude, *point)**2 * count
                            for point, count in subset) / total)

        total_rg = weighted_radius(visits)
        visits.sort(key=lambda item: item[1], reverse=True)
        flags = []
        # Once k includes all visited POIs, the subset radius is unchanged.
        subset_radii = {}
        for k in k_values:
            size = min(int(k), len(visits))
            if size not in subset_radii:
                subset_radii[size] = weighted_radius(visits[:size])
            flags.append(total_rg > 0 and subset_radii[size] > total_rg / 2)
        profiles.append(flags)
    if not profiles:
        warnings.warn('Explorer/returner analysis requires valid home-CBG visits and POI coordinates.')
        return np.full(len(k_values), np.nan)
    return np.mean(profiles, axis=0)


def returner_transition(k_values, fraction_values):
    x, y = np.asarray(k_values), np.asarray(fraction_values)
    if not len(y) or not np.all(np.isfinite(y)):
        return float('nan')
    index = np.searchsorted(y, 0.5)
    if index == 0:
        return float(x[0])
    if index >= len(y):
        return float(x[-1])
    x0, x1 = np.log10(x[index - 1]), np.log10(x[index])
    y0, y1 = y[index - 1], y[index]
    return float(10 ** (x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)))


class MobilityEvaluator:
    def __init__(self, df_real, df_sim, agent_map, cbg_map,
                 cbg_coords=None, poi_coords=None, devices=None, sampling_threshold=0.0):
        self.real = df_real
        self.sim = df_sim
        self.agent_map = agent_map
        self.cbg_map = cbg_map
        self.kl_metrics = RevisedKLMetrics(
            df_real, df_sim, agent_map, cbg_map, POI_CATEGORIES,
            cbg_coords or {}, poi_coords or {}, devices, sampling_threshold)

        # Pre-calc Tracts
        for df in [self.real, self.sim]:
            df['home_tract'] = get_tract_id(df['home_cbg'])
            df['poi_tract'] = get_tract_id(df['poi_cbg'])

    # --- Table 1 Metrics ---

    def metric_trip_distance_kl(self):
        return self.kl_metrics.trip_distance()

    def metric_od_flow_cpc(self):
        # Tract Level
        tables = self.kl_metrics.spatial_inputs()
        if tables is None:
            return float('nan')
        real, sim = tables
        gr = real.groupby(['home_tract', 'poi_tract'])['weight'].sum()
        gs = sim.groupby(['home_tract', 'poi_tract'])['weight'].sum()

        df = pd.DataFrame({'r': gr, 's': gs}).fillna(0)
        r, s = df['r'].values, df['s'].values
        if r.sum() == 0 or s.sum() == 0: return float('nan')
        return np.sum(np.minimum(r / r.sum(), s / s.sum()))

    def metric_visitation_density_mse(self):
        return visitation_density_mse(*self.kl_metrics.spatial_inputs(), sorted(self.kl_metrics.valid_cbgs))

    def metric_paired_category_js(self):
        return paired_category_js(*self.kl_metrics.spatial_inputs(), sorted(self.kl_metrics.valid_cbgs), POI_CATEGORIES)

    def metric_stratified_od_fidelity(self):
        from evaluation.evaluation_stratified import stratified_cpc
        tables = self.kl_metrics.spatial_inputs()
        if tables is None:
            return float('nan')
        return stratified_cpc(*tables, self.cbg_map, self.agent_map)

    # --- Fundamental Laws ---

    def analyze_explorer_returner(self, tables=None):
        k_values = np.arange(1, 51)
        real, sim = tables if tables is not None else (self.real, self.sim)
        real_curve = returner_fraction(real, self.kl_metrics.cbg_coords,
                                       self.kl_metrics.poi_coords, k_values)
        sim_curve = returner_fraction(sim, self.kl_metrics.cbg_coords,
                                      self.kl_metrics.poi_coords, k_values)
        return {
            'k_values': k_values,
            'empirical_fraction': real_curve,
            'simulated_fraction': sim_curve,
            'empirical_k_star': returner_transition(k_values, real_curve),
            'simulated_k_star': returner_transition(k_values, sim_curve),
            'mae': float(np.mean(np.abs(sim_curve - real_curve))),
        }

    def analyze_fundamental_laws(self):
        tables = self.kl_metrics._table1_inputs()
        zipf_rmse = (rank_frequency_rmse(*tables, self.kl_metrics.poi_coords)
                     if tables is not None else float('nan'))

        # 2. Rg (CBG-aggregated visit-weighted activity centers)
        rg_median, rg_kl = self.kl_metrics.radius_of_gyration()

        # 3. Law 3 (empirical and simulated home-CBG activity profiles)
        if tables is not None:
            returners = self.analyze_explorer_returner(tables)
            k_star, mae = returners['simulated_k_star'], returners['mae']
        else:
            k_star = mae = float('nan')

        return zipf_rmse, rg_median, rg_kl, k_star, mae

    # --- Social Segregation ---

    def metric_experienced_segregation(self):
        tables = self.kl_metrics.spatial_inputs()
        if tables is None:
            return float('nan')
        sim = tables[1]
        return experienced_segregation(sim, self.cbg_map)

    def metric_home_cbg_visit_share(self):
        return home_cbg_visit_share(self.kl_metrics.spatial_inputs()[1])

    def metric_income_rank_correlation(self):
        tables = self.kl_metrics.spatial_inputs()
        return income_rank_correlation(tables[1], self.cbg_map) if tables is not None else float('nan')


# ==============================================================================
# 5. Agent Parameters
# ==============================================================================

def analyze_params(config):
    path = config['paths']['policy_functions']
    if not os.path.exists(path): return None
    with open(path, 'r') as f:
        pols = json.load(f)

    pus, ws, a_inc, a_race = [], [], [], []
    if not isinstance(pols, (list, dict)):
        warnings.warn('Policy parameter summary unavailable: expected a list or mapping.')
        return None
    for p in (pols if isinstance(pols, list) else pols.values()):
        try:
            probs = p.get('probs', p.get('exploration_probs', []))
            scores = p.get('scores', p.get('interest_scores', []))
            prefs = p.get('cbg_preferences', {})
            arrays = [np.asarray(v, dtype=float) for v in
                      [probs, scores, list(prefs.get('income', {}).values()), list(prefs.get('race', {}).values())]]
            if any(a.ndim != 1 or not np.isfinite(a).all() for a in arrays):
                raise ValueError('Parameter vectors must be finite one-dimensional arrays.')
            for target, values, statistic in zip([pus, ws, a_inc, a_race], arrays,
                                                  [np.mean, np.std, np.mean, np.mean]):
                if values.size:
                    target.append(float(statistic(values)))
        except (SyntaxError, ValueError, TypeError, KeyError, AttributeError) as exc:
            warnings.warn(f'Policy parameter summary skipped an unsupported policy: {exc}')
    if not any([pus, ws, a_inc, a_race]):
        warnings.warn('Policy parameter summary unavailable: no constant parameter vectors.')
        return None

    def summarize(values, statistic=np.mean):
        return float(statistic(values)) if values else float('nan')

    return {
        'Pu_Mean': summarize(pus),
        'w_SD': summarize(ws),
        'A_Inc_Mean': summarize(a_inc), 'A_Inc_SD': summarize(a_inc, np.std),
        'A_Race_Mean': summarize(a_race), 'A_Race_SD': summarize(a_race, np.std)
    }


# ==============================================================================
# 6. Main
# ==============================================================================

def supplementary(ev):
    rmse, median, rg_kl, k_star, mae = ev.analyze_fundamental_laws()
    return dict(rank_frequency_rmse=rmse, radius_of_gyration_median_km=median,
                radius_of_gyration_kl=rg_kl, returner_k_star=k_star, returner_mae=mae)


def configured_runs(config):
    from TIMA_simulation import simulation_seeds, trajectory_path
    return {seed: trajectory_path(config, seed) for seed in simulation_seeds(config)}


def build_poi_targets(config, comparisons):
    """Use one empirical reference, then take the per-origin minimum across all configured trajectories."""
    proc = DataProcessor(config)
    proc.load_metadata()
    _, cbgs = proc.load_profiles()
    scale = eligible_scales(cbgs, proc.devices, proc.evaluation.get('sampling_threshold', 0.))
    support = sorted(scale)
    def totals(frame):
        eligible = eligible_visits(frame, scale, MAX_DISTANCE_KM)
        return eligible.groupby('home_cbg')['count'].sum().reindex(support, fill_value=0).to_numpy(dtype=np.int64)
    target = totals(proc.process_real_data())
    if target.sum() <= 0:
        raise ValueError('No empirical visits on the requested support.')
    def scope(cfg):
        ctx = cfg.get('_context', {})
        return (cfg['simulation']['city_name'], ctx.get('cbg_prefix') or '', ctx.get('destination_scope', 'origin'))
    for source in [config, *comparisons]:
        if scope(source) != scope(config):
            raise ValueError('Comparison configurations must have the same city and geographic scope.')
        agents = proc.agent_map if source is config else load_agents(source['paths']['agent_profiles'])
        for path in configured_runs(source).values():
            counts = totals(proc.process_sim_data(path, agents))
            np.minimum(target, counts, out=target)
    return pd.DataFrame(dict(home_cbg=support, target_count=target))


def evaluate(config, runs, include_supplementary=False, output_path=None):
    if not runs:
        raise ValueError('At least one seed and trajectory are required.')
    proc = DataProcessor(config)
    proc.load_metadata()
    agents, cbgs = proc.load_profiles()
    real = proc.process_real_data()
    rows, simulated = {}, {}
    city = config['simulation']['city_name']
    stream_city = 'Manhattan' if proc.destination_prefix == '36061' else city
    city_index = proc.evaluation.get('poi_city_index', CITY_INDEX.get(stream_city))
    if type(city_index) is not int or city_index < 0:
        raise ValueError('Set evaluation.poi_city_index to a nonnegative integer for this city.')
    boundaries = config['paths'].get('cbg_boundaries')
    if boundaries:
        from evaluation.evaluation_hotspots import (
            destination_visits, hotspot_neighborhoods, hotspot_statistics, load_boundaries,
        )
        geo = load_boundaries(boundaries, proc.evaluation.get('boundary_cbg_column', 'GEOID'),
                              proc.evaluation.get('year', 2019))
        income_groups = {c: income_level(p) for c, p in cbgs.items()}
    for seed, path in runs.items():
        sim = proc.process_sim_data(path)
        ev = MobilityEvaluator(real, sim, agents, cbgs, proc.cbg_centroids, proc.poi_coords,
                               proc.devices, proc.evaluation.get('sampling_threshold', 0.0))
        ref, weighted_sim = ev.kl_metrics.spatial_inputs()
        support = sorted(ev.kl_metrics.valid_cbgs)
        if not rows:
            if boundaries:
                neighbors = hotspot_neighborhoods(geo, support)
                empirical_visits = destination_visits(ref, neighbors[0], income_groups)
                sim_visit_sum = np.zeros_like(empirical_visits)
            empirical_counts = raw_categories(ref, support, POI_CATEGORIES)
            empirical_weights = ref.groupby('home_cbg').weight.sum().reindex(support, fill_value=0.).to_numpy()
            empirical_social = dict(income_rank_correlation=income_rank_correlation(ref, cbgs),
                                    experienced_segregation=experienced_segregation(ref, cbgs),
                                    home_cbg_visit_share=home_cbg_visit_share(ref))
        simulated[seed] = raw_categories(ev.kl_metrics.raw_sim, support, POI_CATEGORIES)
        metrics = dict(trip_distance_kl=ev.metric_trip_distance_kl(), od_flow_cpc_tract=ev.metric_od_flow_cpc(),
                       visitation_density_mse=ev.metric_visitation_density_mse(),
                       stratified_od_cpc=ev.metric_stratified_od_fidelity(),
                       cbg_paired_js_empirical_weight=ev.metric_paired_category_js(),
                       income_rank_correlation=ev.metric_income_rank_correlation(),
                       experienced_segregation=ev.metric_experienced_segregation(),
                       home_cbg_visit_share=ev.metric_home_cbg_visit_share())
        rows[seed] = dict(metrics=metrics, origin_coverage=ev.kl_metrics.coverage)
        if boundaries:
            sim_visit_sum += destination_visits(weighted_sim, neighbors[0], income_groups)
        if include_supplementary:
            rows[seed]['supplementary'] = supplementary(ev)
        del ev, sim
    target_path = config['paths'].get('poi_sample_targets')
    if target_path:
        target = read_targets(target_path, support)
        source = 'supplied_fixed_targets'
    else:
        target = common_targets(empirical_counts, simulated.values())
        source = 'minimum_over_supplied_runs'
    size = proc.evaluation.get('poi_sampling_size', 10)
    if type(size) is not int or size <= 0:
        raise ValueError('evaluation.poi_sampling_size must be a positive integer.')
    values = sample_aligned_kl(empirical_counts, simulated, empirical_weights, target, city_index, size)
    for seed, (kl, details) in values.items():
        rows[seed]['metrics']['poi_proportion_kl'] = kl
        rows[seed]['poi_sampling'] = details
    summary = {name: summarize_seeds([item['metrics'][name] for item in rows.values()])
               for name in next(iter(rows.values()))['metrics']}
    output = dict(city=city, empirical=empirical_social, runs=rows, summary=summary,
                  poi_target=dict(source=source, positive_cbgs=int((target > 0).sum()),
                                  target_visits=int(target.sum()), sampling_size=size, city_index=city_index))
    if boundaries:
        table, output['hotspots'] = hotspot_statistics(*neighbors, empirical_visits, sim_visit_sum / len(runs))
        output['hotspots']['n_runs'] = len(runs)
        hotspot_path = proc.evaluation.get('hotspot_output')
        if not hotspot_path and output_path is not None:
            dest = Path(output_path)
            hotspot_path = dest.with_name(f'{dest.stem}_hotspots.csv')
        if hotspot_path:
            path = Path(hotspot_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
    if include_supplementary:
        output['policy_parameters'] = analyze_params(config)
    return output


def summarize_seeds(values):
    v = np.asarray(values, dtype=float)
    n = int(np.isfinite(v).sum())
    if not len(v) or n != len(v):
        return dict(mean=None, sd=None, ci95=None, n_defined=n)
    mean = float(v.mean())
    if n == 1:
        return dict(mean=mean, sd=None, ci95=None, n_defined=n)
    sd = float(v.std(ddof=1))
    delta = float(student_t.ppf(.975, n - 1) * sd / np.sqrt(n))
    return dict(mean=mean, sd=sd, ci95=[mean-delta, mean+delta], n_defined=n)


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def main():
    parser = argparse.ArgumentParser(description='Evaluate mobility distributions and social outcomes by seed.')
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--output', type=Path, help='Optional metrics JSON output path.')
    parser.add_argument('--run', action='append', metavar='SEED=PATH',
                        help='Evaluate a trajectory file; repeat to evaluate multiple seeds.')
    parser.add_argument('--supplementary', action='store_true', help='Also evaluate mobility laws and summarize priors.')
    parser.add_argument('--write-poi-targets', type=Path, metavar='CSV',
                        help='Build a common POI target from all configured trajectories and exit.')
    parser.add_argument('--compare-config', action='append', default=[], metavar='YAML',
                        help='Include runs from another condition when building common targets (repeatable).')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.write_poi_targets:
        if args.run or args.output or args.supplementary:
            parser.error('--write-poi-targets uses configured runs and writes only the requested CSV.')
        table = build_poi_targets(config, [load_config(path) for path in args.compare_config])
        args.write_poi_targets.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.write_poi_targets, index=False)
        print(f'Wrote {len(table)} home CBGs, {table.target_count.sum()} target visits.')
        return
    if args.compare_config:
        parser.error('--compare-config is used with --write-poi-targets.')
    if args.run:
        runs = {}
        for item in args.run:
            try:
                raw, path = item.split('=', 1)
                seed = int(raw)
                if seed in runs or seed < 0 or not path:
                    raise ValueError()
            except ValueError:
                parser.error('--run requires a unique nonnegative SEED and a file path: SEED=PATH')
            runs[seed] = path
    else:
        runs = configured_runs(config)
    output = json.dumps(finite_json(evaluate(config, runs, args.supplementary, args.output)), indent=2, allow_nan=False)
    print(output)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + '\n', encoding='utf-8')


if __name__ == "__main__":
    main()
