# Coupling Mobility Theory with Large Language Models for Human Mobility Simulation

![Model overview](assets/fig1.png)

TIMA infers behavioral priors for synthetic residents and uses them to simulate visits to points of interest (POIs).

**On this page:** [Installation](#installation) · [Population initialization](#population-and-agent-initialization) · [City configuration](#city-specific-configuration) · [Behavioral inference](#llm-based-behavioral-inference) · [Simulation](#tima-simulation) · [Demo data](#dummy-mobility-data-for-testing) · [Output and evaluation](#model-output-and-evaluation) · [Runtime](#runtime) · [Examples and rationales](#27-profile-and-trajectory-examples)

## Installation

No non-standard hardware is required. The simulator runs on CPU, and the LLM is called through an API.

From the repository root, using Python 3.12:

```bash
python -m pip install -r requirements.txt
```

Installation is expected to take a few minutes, depending on network speed and which packages are already installed.

## Population and agent initialization

The [NYC initialization roster](agent_initialization/agent_profiles_NYC.json) has one record per synthetic resident: 64,930 residents, 6,493 home census block groups (CBGs), and 1,935 demographic profile types. Each row identifies the resident, their sex, age group, race, industry and home CBG, including its income and education labels. Behavioral priors for the full population are generated at the [inference step](#llm-based-behavioral-inference).

The [CBG profiles](agent_initialization/cbg_profiles_NYC.json) have one record per neighborhood: its CBG identifier, resident population, household income and education indicators, sex/age/race distributions and industry counts.

The [default configuration](config.yaml) uses these files. To generate a population, use the source archives or the prepared NYC tables below.

### Initialize from downloaded archives

| Population data source | Archive to download |
|---|---|
| [SafeGraph Open Census Data: 2019 five-year American Community Survey (ACS)](https://docs.safegraph.com/docs/open-census-data) | `safegraph_open_census_data_2019.tar.gz` |
| [Urban sustainability dataset: Figshare, version 1](https://doi.org/10.6084/m9.figshare.23936787.v1) | `Data_A Satellite Imagery Dataset for Long-Term Sustainable Development in United States Cities.zip` |

Set the paths to the two downloaded archives and run:

```bash
ACS="/path/to/safegraph_open_census_data_2019.tar.gz"
URBAN="/path/to/Data_A Satellite Imagery Dataset for Long-Term Sustainable Development in United States Cities.zip"

python -m agent_initialization.initialize_agents \
  --acs-source "$ACS" --urban-source "$URBAN" \
  --city-name "New York city" --city-key NYC --year 2019 \
  --size 10 --output-dir TIMA_model_input/NYC
```

The initializer selects CBGs by the urban dataset's exact city name, joins their ACS demographic counts to the city and year-specific neighborhood attributes, and writes the population and geographic inputs. `--size` accepts any positive integer and defaults to 10. It sets the citywide average number of residents per CBG: each CBG receives at least one resident, and the initializer generates its population-weighted quota directly.

**Another city.** Reuse the same two archives. For example, to initialize Orlando:

```bash
python -m agent_initialization.initialize_agents \
  --acs-source "$ACS" --urban-source "$URBAN" \
  --city-name "Orlando city" --city-key Orlando --year 2019 \
  --size 10 --output-dir TIMA_model_input/Orlando
```

`--city-key` names the output files. The output directory contains the resident census CSV, `agent_profiles_<city>.json` and `cbg_profiles_<city>.json`, as well as the selected CBG list, ACS counts, neighborhood context, centroids and boundaries. See the [initialization guide](agent_initialization/README.md) for selecting a subset of CBGs or extracting boundaries separately.

### Regenerate NYC from the included tables

The [NYC input tables](data/population/NYC/README.md) and supplied neighborhood composition reproduce the included NYC roster:

```bash
python -m agent_initialization.initialize_agents \
  --census-table data/population/NYC/cbg_extracted_data.csv \
  --context-table data/population/NYC/cbg_context.csv \
  --cbg-context agent_initialization/cbg_profiles_NYC.json \
  --city-key NYC --size 10 --workers 4 --output-dir TIMA_model_input/NYC
```

To use the new files, set `paths.agent_profiles` to `TIMA_model_input/NYC/agent_profiles_NYC.json` and `paths.cbg_profiles` to `TIMA_model_input/NYC/cbg_profiles_NYC.json`. For this table-based route, keep the NYC centroid and boundary paths supplied in `config.yaml`.

## City-specific configuration

Inference, simulation and evaluation read [config.yaml](config.yaml) from the repository root. After initializing Orlando from the archives, for example, update the entries below. Supply POIs, weekly visits and a home-device panel for the same city and evaluation week; keep the other settings in the file.

```yaml
simulation:
  city_name: Orlando
  d_max_km: 1.5
paths:
  agent_profiles: TIMA_model_input/Orlando/agent_profiles_Orlando.json
  cbg_profiles: TIMA_model_input/Orlando/cbg_profiles_Orlando.json
  cbg_geo_data: TIMA_model_input/Orlando/cbg_geographic_data.csv
  cbg_boundaries: TIMA_model_input/Orlando/cbg_boundaries.csv
  poi_data_pattern: /path/to/Orlando_core_poi.csv
  weekly_patterns: /path/to/Orlando_weekly_patterns.csv
  home_panel_summary: /path/to/Orlando_home_panel_summary.csv
  policy_functions: TIMA_inference_output/Orlando/TIMA_behavior_priors.json
  output_dir: TIMA_simulation_output/Orlando
  output_filename: agent_movements_llm.jsonl
```

For a city outside the four study areas, also set `evaluation.poi_city_index` to a distinct nonnegative integer for its POI sampling stream.

## LLM-based behavioral inference

Copy [secrets.example.yaml](secrets.example.yaml) to a local `secrets.yaml` and enter your provider's API key. Select the provider (`anthropic`, `openrouter`, `openai` or `google`) and model under `llm_generation` in `config.yaml`. Use a separate `paths.policy_functions` file for each city and model.

**Regular week.** Leave `situational_context.file: null` to use the [regular prompts](contexts/regular/), then run:

```bash
python query_behavior_priors.py --config config.yaml
```

The output at `paths.policy_functions` contains POI-category preferences, neighborhood affinity weights and exploration probabilities for each profile type. `inference.representative_seed` (default 42) selects one resident of each type to supply the home-neighborhood context in the prompt. The regular-week distance-exponent settings are under `inference.infer_alpha` and `simulation.alpha` in [config.yaml](config.yaml).

**Pandemic or storm.** Generate the regular priors first. Then select one scenario in the same NYC configuration and rerun the inference command:

```yaml
situational_context:
  file: contexts/Manhattan-pandemic/context.json
```

The JSON selects the geographic scope and simulation window. The linked text files contain the actual prompts:

| Scenario | Configuration | POI-category preferences | Neighborhood affinity | Exploration dynamics |
|---|---|---|---|---|
| Regular week | `file: null` | [Interest](contexts/regular/interest.txt) | [Affinity](contexts/regular/preference.txt) | [Exploration](contexts/regular/dynamics.txt) |
| Manhattan pandemic | [Context JSON](contexts/Manhattan-pandemic/context.json) | [Interest](contexts/Manhattan-pandemic/interest.txt) | [Affinity](contexts/Manhattan-pandemic/preference.txt) | [Exploration](contexts/Manhattan-pandemic/dynamics.txt) |
| Manhattan storm | [Context JSON](contexts/Manhattan-storm/context.json) | [Interest](contexts/Manhattan-storm/interest.txt) | [Affinity](contexts/Manhattan-storm/preference.txt) | [Exploration](contexts/Manhattan-storm/dynamics.txt) |

Both event configurations select Manhattan origins and destinations from the NYC inputs. Keep the selected scenario for simulation and evaluation. With the pandemic context selected and `simulation.alpha: default`, the simulator multiplies the base exponent of 2 by the inferred pandemic multiplier for each profile type.

### Configure your own situational context

Copy an [event folder](contexts/Manhattan-pandemic/) to, for example, `contexts/my-scenario/`. In its `context.json`, set `name` to `my-scenario` and choose the geographic scope and visit window. Edit the three prompts in that folder: `interest.txt` for POI categories, `preference.txt` for neighborhood affinity, and `dynamics.txt` for exploration and distance decay. Keep the templates' output fields, set `situational_context.file` to `contexts/my-scenario/context.json`, and run the inference command above with the city's regular priors in place.

## TIMA simulation

Once the priors are saved, run:

```bash
python TIMA_simulation.py --config config.yaml
```

| Setting in [config.yaml](config.yaml) | What it controls |
|---|---|
| `simulation.num_steps` | Visits per resident (default 50). |
| `simulation.seed` or `simulation.seeds` | One run (e.g. `seed: 1001`) or a list of runs (default seeds 1001–1010). Specify one of the two keys. |
| `simulation.num_workers` | CPU workers within each run (default 10). |
| `simulation.d_max_km` | Neighborhood radius for counting nearby opportunities by POI category. |
| `simulation.alpha` | Regular-week distance exponent: `default` uses 2; a positive number fixes it; `profile` reads each type's inferred exponent. |

**Scenario timing.** A scenario can cover the whole week or only specified visits. For a shorter event, the simulator combines those visits with regular visits from the same seed (e.g., steps 37–43 in the [storm configuration](contexts/Manhattan-storm/context.json)). The resulting full week can then be compared with weekly observations.

With the default seed list, trajectories are written to `TIMA_simulation_output/seed_<seed>/agent_movements_llm.jsonl`. A scalar `simulation.seed` writes directly into `paths.output_dir`. Scenario results use the `<city>/contexts/<scenario>/` subdirectory under that output directory.

## Dummy mobility data for testing

The default NYC configuration points to three demonstration inputs:

| Input | Contents |
|---|---|
| [Core POIs](data/core_poi/NYC_core_poi_dummy.csv) | Replacement POI identifiers and perturbed coordinates. |
| [Weekly visit patterns](data/Weekly_patterns/Week-2019-06-10/2019-06-10-weekly-patterns_NYC_dummy.csv) | Example visits using the matching replacement POI identifiers. |
| [Weekly home panel](data/Weekly_home_panel_summary/2019-06-10-home-panel-summary_NYC_dummy.csv) | Synthetic resident-device counts by home CBG. |

These files can be used to exercise the workflow. For empirical evaluation, point the three paths to the corresponding licensed inputs for the study city and week. SafeGraph’s licensing restrictions prevent redistribution of the original mobility records.

## Model output and evaluation

### Simulator output format

Each line of the trajectory JSONL file records one visit. For example:

```jsonl
{"agent_id":"0","home_cbg":"360470405001","time_step":1,"poi_id":"demo-poi-1","poi_cbg":"360470405001","category":"Accommodation and Food Services","action":"explore","dist_km":0.32}
{"agent_id":"0","home_cbg":"360470405001","time_step":2,"poi_id":"demo-poi-1","poi_cbg":"360470405001","category":"Accommodation and Food Services","action":"return","dist_km":0.0}
```

`agent_id` identifies the synthetic resident. `home_cbg` is the origin; `poi_id`, `poi_cbg` and `category` describe the destination. `time_step` is the visit step and `action` indicates exploration or return. `dist_km` is the distance from the preceding location (the home centroid on the first step). The trip-distance evaluation instead measures each destination from the home centroid.

### Run the evaluation

In the regular week beginning June 10, 2019, the empirical data recorded eligible visits from residents of 6,263 of the 6,493 CBGs in the New York City roster.

Set `paths.weekly_patterns` and `paths.home_panel_summary` to the observed visits and device panel for the week being scored. For a scenario comparison, use the event week and choose comparable regular weeks as the baseline; see [reference-week settings](evaluation/README.md#reference-weeks).

```bash
python TIMA_analyze.py --config config.yaml --output metrics.json
```

| What is compared | Evaluation metrics |
|---|---|
| Travel and destination visitation | Trip-distance KL divergence; destination-CBG visitation-density mean squared error. |
| Origin–destination flows | Tract-level common part of commuters (CPC); demographic-group OD CPC. |
| POI-category shares | KL divergence of category-share distributions; weighted within-home-CBG Jensen–Shannon divergence. |
| Income and home-neighborhood visits | Home–destination income-rank correlation; experienced income segregation; weighted share of visits inside the visitor's home CBG. |

`metrics.json` contains per-seed values (`runs`), means and 95% t intervals (`summary`), and the observed social metrics (`empirical`). For example, home-CBG visit share is the weighted number of visits ending in the visitor's own CBG divided by all weighted visits. See the [metric formulas and output keys](evaluation/README.md).

With `paths.cbg_boundaries` set, the evaluator averages weighted destination-CBG visits across runs for each home-CBG income group (high and low), then identifies hotspots. The top-level `hotspots` entry reports overlap with observed hotspots; `metrics_hotspots.csv` beside the JSON contains the CBG-level results. `evaluation.boundary_cbg_column` names the polygon file's CBG identifier column (`CBG Code` for the included NYC boundaries).

For rank–frequency, radius of gyration, returners and behavioral-prior summaries, run:

```bash
python TIMA_analyze.py --config config.yaml --supplementary --output extended_metrics.json
```

## Runtime

### Simulation

Set the number of CPU workers per simulation run with `simulation.num_workers` in [config.yaml](config.yaml#L4). On the University of Virginia's Rivanna/Afton HPC system, Slurm allocated 24 CPU cores per job on an AMD EPYC 9454 node (Linux kernel `4.18.0-553.124.1.el8_10.x86_64`). Elapsed time is measured from job start to exit and includes input loading, the 50-visit simulation, trajectory output and verification. Elapsed time and peak memory are means over ten runs per city.

| City | Workers | Elapsed time (s) | Peak memory (GiB) |
|---|---:|---:|---:|
| New York City | 24 | 164.4 | 4.25 |
| Chicago | 24 | 61.5 | 2.714 |
| Orlando | 24 | 17 | 1.252 |
| Norfolk–Virginia Beach | 24 | 21.7 | 0.992 |

On a Mac mini (Apple M4, 10-core CPU, 16 GB unified memory, macOS 15.3.1), we measured elapsed time from process start to exit for one run per city (seed 1001).

| City | Workers | Elapsed time (s) | Peak memory (GiB) |
|---|---:|---:|---:|
| New York City | 8 | 472.046 | 3.013 |
| Chicago | 8 | 153.49 | 1.895 |
| Orlando | 4 | 14.03 | 0.302 |
| Norfolk–Virginia Beach | 10 | 21.507 | 0.699 |

### Evaluation

Both platforms scored the same seed-1001 trajectories once per city using one process and one numerical thread. Each HPC evaluation used one CPU. Elapsed time is measured from process start to exit and includes scoring and verification.

| City | HPC elapsed time (s) | HPC peak memory (GiB) | M4 elapsed time (s) | M4 peak memory (GiB) |
|---|---:|---:|---:|---:|
| New York City | 77.398 | 2.049 | 34.668 | 1.411 |
| Chicago | 33.635 | 1.085 | 12.452 | 0.601 |
| Orlando | 32.022 | 0.606 | 3.39 | 0.215 |
| Norfolk–Virginia Beach | 35.222 | 0.346 | 3.744 | 0.268 |

HPC peak memory includes the job’s file cache; M4 peak memory is the sampled process-tree footprint.

## 27 profile and trajectory examples

The [27 Manhattan examples](examples/profiles_and_trajectories/README.md) include one synthetic resident for each combination of three home-CBG income levels, three race groups and three age groups. Each [profile](examples/profiles_and_trajectories/profiles_27.json) is paired with a [50-visit simulated trajectory](examples/profiles_and_trajectories/trajectories_27.csv). The [regular-week rationales for all 27 profiles](examples/profiles_and_trajectories/rationale_27.md) give the model's explanations for POI-category preferences, neighborhood affinity and exploration probabilities. See the [selection procedure](examples/profiles_and_trajectories/README.md#selection-procedure) and the [three highlighted affinity examples](examples/profiles_and_trajectories/affinity_rationales.md).
