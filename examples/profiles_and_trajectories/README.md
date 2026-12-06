# Manhattan profile and trajectory examples

[profiles_27.json](profiles_27.json) contains one selected profile for each combination of home-CBG income (low, medium, high), race (White, Black, Other) and age (under 18, 18–60, over 60). The same labels, T01–T27, identify each profile across the files.

[rationale_27.md](rationale_27.md) gives three regular-week model responses per profile: POI-category preferences, neighborhood affinity and exploration probabilities. [trajectories_27.csv](trajectories_27.csv) contains one 50-visit simulated trajectory per profile; filter the `example` column to follow a resident's visits in order.

To avoid redistributing locations from the licensed SafeGraph data, the example CSV omits original POI IDs, destination CBG IDs and coordinates. Each visit gives the POI category, distance from home (km), and whether the destination lies in the home CBG. From the second visit onward it also gives the distance from the previous visit (km). A label such as `L1` denotes the same venue within that trajectory.

Use each example's `agent_id` to look up the resident in the `id` field of the [NYC initialization roster](../../agent_initialization/agent_profiles_NYC.json). The [three neighborhood affinity rationales](affinity_rationales.md) correspond to T02 (resident `184384`), T23 (`214553`) and T18 (`215295`).

## Selection procedure

[profile_candidates.json](profile_candidates.json) lists the ten profile IDs closest to the group mean in each of the 27 income × race × age groups. The candidate pool comprised 1,324 NYC profile types with at least one Manhattan resident.

The recorded timestamp used in the analysis, **November 22, 2026, 7:54:22.973 p.m. in New York (EST, UTC−05:00)**, converts to Unix time in milliseconds: `1795395262973`. The [selection script](select_examples.py) uses this fixed PCG64 seed to draw one profile per group, then continues the same random stream to reproduce the three affinity examples: **T02, T23 and T18**. Run it from the repository root:

```bash
python examples/profiles_and_trajectories/select_examples.py
```

For each selected profile type, we ranked its candidate trajectories on three measures: Jensen–Shannon divergence from the type’s mean six-category POI visit mix, absolute difference from its mean home-CBG visit share, and mean absolute difference from its typical trip-length distribution (the median at each of the 49 sorted inter-visit distances). The trajectory with the lowest sum of ranks was selected. Ties were broken by lower divergence, then by simulation seed and agent ID in ascending order.

The command above reproduces the profile draw using the included files. To repeat the trajectory selection, pass all 50-visit candidates for Manhattan residents of one selected type from the ten NYC regular-week simulations (seeds 1001–1010) to `representative_trajectory(candidates)`. Each candidate needs `category_shares`, `home_share`, `legs_km`, `seed`, and `agent_id`. The repository includes the 27 selected trajectories, not the full candidate pool.
