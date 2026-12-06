import csv
import json
import unittest
from collections import defaultdict
from datetime import datetime

from examples.profiles_and_trajectories.select_examples import HERE, PROFILE_SEED, select_profiles


class ProfileExamplesTest(unittest.TestCase):
    def test_replay_and_link_visits(self):
        profiles = json.loads((HERE / "profiles_27.json").read_text())
        manifest = json.loads((HERE / "profile_candidates.json").read_text())
        recorded = datetime.fromisoformat(manifest["new_york_timestamp"])
        self.assertEqual(round(recorded.timestamp() * 1000), PROFILE_SEED)
        chosen, affinity = select_profiles(manifest, profiles)
        self.assertEqual(chosen, profiles)
        self.assertEqual([p["slot"] for p in affinity], ["T02", "T23", "T18"])
        with (HERE / "trajectories_27.csv").open() as f:
            groups = defaultdict(list)
            for r in csv.DictReader(f):
                groups[r["example"]].append(r)
        self.assertEqual(set(groups), {p["slot"] for p in profiles})
        for p in profiles:
            visits = groups[p["slot"]]
            self.assertEqual([int(r["step"]) for r in visits], list(range(1, 51)))
            self.assertEqual({r["type_id"] for r in visits}, {p["type_id"]})
            self.assertEqual({(r["agent_id"], int(r["seed"])) for r in visits},
                             {(p["agent_id"], p["simulation_seed"])})
