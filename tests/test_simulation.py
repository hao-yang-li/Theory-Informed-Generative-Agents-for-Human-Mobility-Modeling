import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mobility_engine import exploration_probability, gravity_probabilities, stable_agent_seed
from TIMA_simulation import get_agent_type_key, load_inputs, resolve_alpha, run, simulation_seeds


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def write_csv(path, fields, values):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(values)


def fixture(d):
    homes = ('000000000001', '000000000002')
    profiles = [dict(id=i, CBG=h, sex='Female', age_group='adult', race='Other',
                     industry='Other', home_cbg_edu='Medium', home_cbg_income_level='Low')
                for i, h in enumerate(homes * 2)]
    write_json(d/'agents.json', profiles)
    write_json(d/'cbgs.json', [dict(census_block_group=h, home_cbg_income_level='Low',
                                     race_distribution={'Other': 1}) for h in homes])
    write_csv(d/'geo.csv', ['census_block_group', 'latitude', 'longitude'],
              [(homes[0], 1., 1.), (homes[1], 1., 1.01)])
    ids = [f'p{i}' for i in range(36)]
    write_csv(d/'core.csv', ['poi_id', 'latitude', 'longitude', 'naics_code'],
              [(p, 1.+i/1600., 1.+i/2400., [42, 51, 61, 62, 71, 72][i%6]) for i, p in enumerate(ids)])
    write_csv(d/'weekly.csv', ['safegraph_place_id', 'poi_cbg'],
              [(p, homes[i%2]) for i, p in enumerate(ids)])
    row = dict(agent_type_key=list(get_agent_type_key(profiles[0])), scores=[1/6]*6,
               cbg_preferences={'income': dict(Low=1., Medium=1., High=1.),
                                'race': dict(White=1., Black=1., Other=1.)},
               probs=[.59, .46, .34, .27, .21, .16])
    write_json(d/'priors.json', [row])
    conf = dict(simulation=dict(city_name='Example', d_max_km=.675, seed=1001, num_workers=1),
                paths=dict(agent_profiles=str(d/'agents.json'), cbg_profiles=str(d/'cbgs.json'),
                           policy_functions=str(d/'priors.json'), cbg_geo_data=str(d/'geo.csv'),
                           poi_data_pattern=str(d/'core.csv'), weekly_patterns=str(d/'weekly.csv'),
                           output_dir=str(d/'out'), output_filename='visits.jsonl'))
    return conf, row


class SimulationTests(unittest.TestCase):
    def test_alpha_modes(self):
        self.assertEqual(resolve_alpha('default', {}), 2.)
        self.assertEqual(resolve_alpha(.05, {'alpha': 1.1}), .05)
        self.assertEqual(resolve_alpha(14, {'alpha': 1.1}), 14.)
        self.assertEqual(resolve_alpha('profile', {'alpha': 1.3}), 1.3)
        self.assertEqual(resolve_alpha('profile', {'alpha_multiplier': 1.5}, event=True), 3.)
        self.assertEqual(resolve_alpha(3., {'alpha_multiplier': .5}, event=True), 1.5)
        for invalid in (False, None, '2.5', 0, -2, float('nan'), float('inf')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                resolve_alpha(invalid, {})

    def test_band_edges_and_gravity(self):
        self.assertEqual(stable_agent_seed(1001, 'NorfolkandVirginia_Beach', 'a1'),
                         stable_agent_seed(1001, 'Norfolk&Virginia Beach', 'a1'))
        curve = (.5, .4, .3, .2, .1, 0.)
        self.assertEqual([exploration_probability(i, curve) for i in (0, 1, 4, 5, 10, 15, 20, 25, 49)],
                         [1., .5, .5, .4, .3, .2, .1, 0., 0.])
        d, a = np.array([.001, .01, 1., 2.]), np.array([1., 2., 3., 4.])
        raw = a / np.maximum(d, .01)**2
        np.testing.assert_allclose(gravity_probabilities(d, a, 2.), raw / raw.sum())
        np.testing.assert_allclose(gravity_probabilities(d, a, 1e300), [1/3, 2/3, 0., 0.])
        self.assertIsNone(gravity_probabilities(d, np.zeros(4), 2.))

    def test_output_reproducible_across_workers_and_seed_modes(self):
        with TemporaryDirectory() as tmp:
            c, _ = fixture(Path(tmp))
            one, = run(c)
            data = one.read_bytes()
            events = [json.loads(s) for s in data.splitlines()]
            self.assertEqual(len(events), 200)
            for i in range(4):
                visits = [r for r in events if r['agent_id'] == i]
                self.assertEqual([v['time_step'] for v in visits], list(range(1, 51)))
                known = set()
                for v in visits:
                    self.assertEqual(v['action'], 'return' if v['poi_id'] in known else 'explore')
                    known.add(v['poi_id'])
            del c['simulation']['seed']
            c['simulation'].update(seeds=[1001, 1002], num_workers=2)
            self.assertEqual(simulation_seeds(c), (1001, 1002))
            first, second = run(c)
            self.assertEqual(first.parent.name, 'seed_1001')
            self.assertEqual(first.read_bytes(), data)
            self.assertNotEqual(second.read_bytes(), data)

    def test_invalid_profile_fails_before_output(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            c, _ = fixture(d)
            c['simulation']['alpha'] = 'profile'
            with self.assertRaisesRegex(ValueError, 'Profile alpha'):
                run(c)
            self.assertFalse((d/'out').exists())

    def test_event_uses_typical_alpha_and_preserves_visit_history(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            c, row = fixture(d)
            c['simulation']['alpha'] = 'profile'
            c['paths'].update(regular_policy_functions=str(d/'priors.json'), policy_functions=str(d/'event.json'))
            ctx = c['_context'] = dict(event_steps_0_based=[1, 3], cbg_prefix='000000000001',
                                       destination_scope='city')
            write_json(d/'context.json', ctx)
            write_json(d/'priors.json', [dict(row, alpha=1.4, probs=[0.]*6)])
            write_json(d/'event.json', [dict(row, alpha_multiplier=1.7, probs=[1.]*6)])
            agents, index, policies, window = load_inputs(c)
            self.assertEqual((len(agents), len(set(index.cbg)), window), (2, 2, [1, 3]))
            regular, event = policies[agents[0].type_key]
            self.assertEqual((regular.alpha, event.alpha), (1.4, 3.4))
            path, = run(c)
            records = [json.loads(s) for s in path.read_text().splitlines()]
            self.assertEqual([r['action'] for r in records[:6]],
                             ['explore', 'explore', 'explore', 'explore', 'return', 'return'])
            ctx.update(event_steps_0_based=None, destination_scope='origin')
            write_json(d/'context.json', ctx)
            _, index, policies, _ = load_inputs(c)
            self.assertEqual(len(set(index.cbg)), 1)
            self.assertEqual(policies[agents[0].type_key][1].alpha, 3.4)
            write_json(d/'priors.json', [row])
            with self.assertRaisesRegex(ValueError, 'Profile alpha'):
                load_inputs(c)

    def test_impossible_visit_does_not_replace_output(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            c, row = fixture(d)
            write_json(d/'priors.json', [dict(row, probs=[1.]*6)])
            (d/'out').mkdir()
            prior_file = d/'out'/'visits.jsonl'
            prior_file.write_text('previous completed run')
            with self.assertRaisesRegex(ValueError, 'no eligible unvisited POI'):
                run(c)
            self.assertEqual(prior_file.read_text(), 'previous completed run')

    def test_splice_preserves_records_from_two_independent_histories(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            c, row = fixture(d)
            read = lambda p: [json.loads(s) for s in p.read_text().splitlines()]
            regular = read(run(c)[0])
            c['paths'].update(regular_policy_functions=str(d/'priors.json'), policy_functions=str(d/'event.json'))
            ctx = c['_context'] = dict(event_steps_0_based=None, destination_scope='origin', event_mode='whole_week')
            write_json(d/'event.json', [dict(row, alpha_multiplier=1.7, probs=[.1]*6)])
            write_json(d/'context.json', ctx)
            shock = read(run(c)[0])
            ctx.update(event_mode='splice', event_steps_0_based=[36, 42])
            write_json(d/'context.json', ctx)
            mixed = read(run(c)[0])
            for i in range(4):
                origin = slice(i*50, (i+1)*50)
                base, event, got = regular[origin], shock[origin], mixed[origin]
                self.assertNotEqual(base[36:43], event[36:43])
                self.assertEqual(got[:36] + got[43:], base[:36] + base[43:])
                self.assertEqual(got[36:43], event[36:43])


if __name__ == '__main__':
    unittest.main()
