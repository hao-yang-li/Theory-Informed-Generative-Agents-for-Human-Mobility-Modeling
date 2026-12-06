import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from TIMA_analyze import MobilityEvaluator, POI_CATEGORIES, VISIT_COLUMNS, build_poi_targets, evaluate, finite_json, summarize_seeds
from evaluation.flows import eligible_scales, home_cbg_visit_share
from evaluation.poi_sampling import common_targets, draw_counts, read_targets, sample_aligned_kl


A, B, C, D = (f'{i:011d}1' for i in range(1, 5))


def profiles():
    return {h: dict(census_block_group=h, home_cbg_population=pop, home_cbg_income=income,
                    home_cbg_income_level=group, home_cbg_edu=group, race_distribution={'White': 1},
                    sex_distribution={'Male': 1}, age_distribution={'18 to 60 years': 1},
                    industry_counts={'Construction': 1})
            for h, pop, income, group in [(A, 100, 100, 'Low'), (B, 40, 200, 'Medium'),
                                          (C, 60, 300, 'High'), (D, 50, 0, 'Low')]}


def visits(rows):
    return pd.DataFrame([(h, d, pid, POI_CATEGORIES[k], n, km) for h, d, pid, k, n, km in rows],
                        columns=VISIT_COLUMNS)


class EvaluationTests(unittest.TestCase):
    def test_hand_calculated_flow_and_social_metrics(self):
        real = visits([(A,A,'p1',0,2,1), (A,B,'p2',2,6,2), (B,A,'p3',5,2,2), (C,C,'p4',1,2,3),
                       (C,B,'far',0,1000,101)])
        sim = visits([(A,A,'p1',0,3,1), (A,B,'p2',2,1,2), (B,B,'p2',2,5,3), (D,A,'p1',0,50,1)])
        ev = MobilityEvaluator(real, sim, {}, profiles(), devices={A:10, B:8, C:10, D:10})
        r, s = ev.kl_metrics.spatial_inputs()
        self.assertEqual(r.groupby('home_cbg').weight.sum().to_dict(), {A:80, B:10, C:12})
        self.assertEqual(s.groupby('home_cbg').weight.sum().to_dict(), {A:80, B:10})
        cover = ev.kl_metrics.coverage
        self.assertEqual((cover['empirical_zero_with_simulated_visits_cbgs'], cover['empirical_positive_sim_zero_cbgs']), (1, 1))
        self.assertAlmostEqual(cover['empirical_unmatched_visit_share'], 12/102)
        od = 20/102 + 20/90
        self.assertAlmostEqual(ev.metric_od_flow_cpc(), od)
        self.assertAlmostEqual(ev.metric_stratified_od_fidelity(), (2*(.5/3) + 3.5*od)/6)
        delta = 1 - math.log1p(30)/math.log1p(60)
        mse = (2*delta**2 + (math.log1p(12)/math.log1p(60))**2)/4
        self.assertAlmostEqual(ev.metric_visitation_density_mse(), mse)
        js_a = 1 + .25*math.log2(.25) + .75*math.log2(.75)
        self.assertAlmostEqual(ev.metric_paired_category_js(), (80*js_a + 10)/90)
        self.assertAlmostEqual(ev.metric_home_cbg_visit_share(), 70/90)
        self.assertAlmostEqual(home_cbg_visit_share(r), 32/102)
        self.assertAlmostEqual(ev.metric_income_rank_correlation(), .5)
        self.assertAlmostEqual(ev.metric_experienced_segregation(), 1 - (2/27))
        # Three occupied distance bins and 48 empty (including the overflow bin).
        p = np.array([60,20,10] + [0]*48) + 1e-10
        q = np.array([20,70,12] + [0]*48) + 1e-10
        p, q = p/p.sum(), q/q.sum()
        self.assertAlmostEqual(ev.metric_trip_distance_kl(), sum(p*np.log(p/q)))

    def test_undefined_support_and_registered_labels(self):
        p = profiles()
        self.assertEqual(eligible_scales(p, {A:0, B:None, C:float('nan'), D:5}, 0), {D:10})
        real = visits([(A,A,'p',0,1,1)])
        sim = visits([])
        ev = MobilityEvaluator(real, sim, {}, p, devices={A:10})
        self.assertTrue(math.isnan(ev.metric_od_flow_cpc()))
        self.assertTrue(math.isnan(ev.metric_paired_category_js()))
        self.assertEqual(finite_json({'od': ev.metric_od_flow_cpc()}), {'od': None})
        self.assertAlmostEqual(ev.metric_visitation_density_mse(), 1)
        del p[A]['home_cbg_income_level']
        with self.assertRaisesRegex(ValueError, 'home_cbg_income_level'):
            ev.metric_stratified_od_fidelity()

    def test_seed_summary_uncertainty(self):
        self.assertEqual(summarize_seeds([3.]), dict(mean=3., sd=None, ci95=None, n_defined=1))
        self.assertEqual(summarize_seeds([1., np.nan]), dict(mean=None, sd=None, ci95=None, n_defined=1))
        summary = summarize_seeds([1., 3.])
        self.assertAlmostEqual(summary['mean'], 2)
        self.assertAlmostEqual(summary['sd'], math.sqrt(2))
        np.testing.assert_allclose(summary['ci95'], [2-12.706204736, 2+12.706204736])

    def test_poi_draws_support_and_shortages(self):
        counts = np.array([[9,1,0,0,0,0,0], [0,8,2,0,0,0,0], [2,0,5,0,0,0,3], [0,0,0,0,0,0,0]])
        full = counts.sum(axis=1)
        t = np.array([5, 7, 6, 0])
        draw = draw_counts(counts, t, np.random.default_rng(1))
        np.testing.assert_array_equal(draw.sum(axis=1), t)
        self.assertTrue(((draw >= 0) & (draw <= counts)).all())
        shifted = counts.copy()
        shifted[1] = 0
        np.testing.assert_array_equal(common_targets(counts, (counts, shifted)), [10,0,10,0])
        vals = sample_aligned_kl(counts, {1: counts, 2: shifted}, np.array([10.,5.,8.,0.]), full, 0)
        self.assertAlmostEqual(vals[1][0], 0)
        self.assertGreater(vals[2][0], 0)
        self.assertEqual(vals[2][1], dict(draws=20, short_cbgs=1, short_visits=10,
                         sim_draw_visits=20, positive_target_zero_sim_cbgs=1, defined_draws=20))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'targets.csv'
            pd.DataFrame({'home_cbg':[D,C,B,A], 'target_count':[0,6,7,5]}).to_csv(path,index=False)
            np.testing.assert_array_equal(read_targets(path,[A,B,C,D]), t)
            with self.assertRaisesRegex(ValueError, 'cover each'):
                read_targets(path, [A,B,C])

    def test_end_to_end_two_seed_synthetic_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            def csv(name, rows):
                p = base/(name+'.csv')
                pd.DataFrame(rows).to_csv(p, index=False)
                return str(p)
            def js(name, obj):
                p = base/(name+'.json')
                p.write_text(json.dumps(obj))
                return str(p)
            cbgs = profiles()
            agents = [dict(id=h, CBG=h, home_cbg_edu=p['home_cbg_edu'], home_cbg_income_level=p['home_cbg_income_level'])
                      for h,p in cbgs.items()]
            hs = list(cbgs)
            paths = dict(agent_profiles=js('agents', agents), cbg_profiles=js('cbgs', cbgs),
                cbg_geo_data=csv('geo', [{'census_block_group':h,'latitude':40+i/100,'longitude':-74} for i,h in enumerate(hs)]),
                home_panel_summary=csv('devices',[{'census_block_group':h,'number_devices_residing':10} for h in hs]),
                poi_data_pattern=csv('pois',[dict(poi_id=f'p{i}', latitude=40.001+i/100, longitude=-74., naics_code=code)
                                             for i,code in enumerate((4411,6111,6211,7211))]),
                weekly_patterns=csv('weekly',[dict(poi_id=f'p{i}', poi_cbg=h, visitor_home_cbgs=json.dumps({h:3, hs[i-1]:1}))
                                              for i,h in enumerate(hs)]))
            config = dict(paths=paths, simulation=dict(city_name='NYC'))
            runs = {}
            for seed in (1001, 1002):
                movements = [dict(agent_id=o, home_cbg=o, poi_id=f'p{i}') for i,h in enumerate(hs)
                             for o in (h,h,h,hs[i-1])]
                path = base/f'{seed}.jsonl'
                path.write_text(''.join(json.dumps(row)+'\n' for row in movements))
                runs[seed] = path
            result = evaluate(config, runs)
            self.assertEqual(result['poi_target']['source'], 'minimum_over_supplied_runs')
            self.assertEqual(len(result['summary']), 9)
            for row in result['runs'].values():
                m = row['metrics']
                for key in ('trip_distance_kl','cbg_paired_js_empirical_weight','visitation_density_mse','poi_proportion_kl'):
                    self.assertAlmostEqual(m[key], 0)
                self.assertAlmostEqual(m['od_flow_cpc_tract'], 1)
                self.assertAlmostEqual(m['home_cbg_visit_share'], result['empirical']['home_cbg_visit_share'])
            self.assertEqual(result['summary']['home_cbg_visit_share']['sd'], 0)
            paths['poi_sample_targets'] = csv('fixed', [{'home_cbg':h,'target_count':3} for h in hs])
            fixed = evaluate(config, runs)
            self.assertEqual(fixed['poi_target']['source'], 'supplied_fixed_targets')
            self.assertEqual(fixed['poi_target']['target_visits'], 12)
            self.assertEqual(fixed['runs'][1002]['poi_sampling']['draws'], 20)
            self.assertTrue(np.isfinite(fixed['runs'][1001]['metrics']['poi_proportion_kl']))
            # Same simulation seed in two conditions; one condition lacks all visits from home A.
            other = base/'other.jsonl'
            other.write_text(''.join(json.dumps(row)+'\n' for row in movements if row['home_cbg'] != A))
            cfg = dict(config, simulation=dict(city_name='NYC', seed=1001),
                       paths=dict(paths, output_dir=str(base), output_filename='1001.jsonl'))
            comparison = dict(cfg, paths=dict(cfg['paths'], output_filename='other.jsonl'))
            targets = build_poi_targets(cfg, [comparison])
            self.assertEqual(targets.set_index('home_cbg').target_count.to_dict(), {A:0, B:4, C:4, D:4})

            # In run 2 all visits from the high-income home go to A. Its single
            # record represents the same empirical origin mass (24) as run 1.
            shifted = [row for row in movements if row['home_cbg'] != C]
            shifted.append(dict(agent_id=C, home_cbg=C, poi_id='p0'))
            runs[1002].write_text(''.join(json.dumps(row)+'\n' for row in shifted))
            reference = evaluate(config, runs)
            from shapely.geometry import box
            paths['cbg_boundaries'] = csv('boundaries', [
                {'CBG Code': h, 'Boundary': box(i, 0, i + 1, 1).wkt} for i, h in enumerate(hs)])
            config['evaluation'] = {'boundary_cbg_column': 'CBG Code'}
            dest = base/'results'/'metrics.json'
            spatial = evaluate(config, runs, output_path=dest)
            self.assertEqual(finite_json(spatial['runs']), finite_json(reference['runs']))
            self.assertEqual(spatial['summary'], reference['summary'])
            hotspot = spatial['hotspots']
            self.assertEqual((hotspot['n_cbgs'], hotspot['n_runs']), (4, 2))
            self.assertEqual(set(hotspot['groups']), {'High', 'Low'})
            self.assertEqual([p.name for p in dest.parent.iterdir()], ['metrics_hotspots.csv'])
            def read_visits(path):
                table = pd.read_csv(path, dtype={'cbg': str})
                return table.pivot(index='cbg', columns=['group', 'model'], values='visits').loc[hs]
            output_csv = dest.with_name('metrics_hotspots.csv')
            counts = read_visits(output_csv)
            np.testing.assert_allclose(counts['High', 'Real Data'], [0, 0, 18, 6])
            np.testing.assert_allclose(counts['High', 'TIMA'], [12, 0, 9, 3])
            for model in ('Real Data', 'TIMA'):
                np.testing.assert_allclose(counts['Low', model], [35, 10, 0, 15])
            detail = pd.read_csv(output_csv, dtype={'cbg': str}).set_index(['cbg', 'group', 'model'])
            # At C the neighbors B and D receive 3 visits; the total outside C is 15.
            self.assertAlmostEqual(detail.loc[(C, 'High', 'TIMA'), 'gi'], 3/15)

            custom = base/'single.csv'
            config['evaluation']['hotspot_output'] = str(custom)
            single = evaluate(config, {1002: runs[1002]})
            self.assertEqual(single['hotspots']['n_runs'], 1)
            np.testing.assert_allclose(read_visits(custom)['High', 'TIMA'], [24, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
