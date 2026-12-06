# Population and neighborhood inputs

The initializer fits a joint distribution to ACS sex × age, race, and sex × industry margins using iterative proportional fitting (IPF). Set `--size` to any positive integer (default: 10). The city total equals size times the number of CBGs and is allocated by resident population, with at least one agent per CBG. Each CBG draws its own quota directly. Shared residents retain their synthetic IDs across sizes. The demographic sampling seed is 1001.

Home-CBG income and education are classified within each city into Low, Medium and High using median household income and the local higher-education population count, respectively.

## Reproduce the NYC roster

From the repository root:

```bash
python -m agent_initialization.initialize_agents --city-key NYC --size 10 --workers 4 \
  --census-table data/population/NYC/cbg_extracted_data.csv \
  --context-table data/population/NYC/cbg_context.csv \
  --cbg-context agent_initialization/cbg_profiles_NYC.json \
  --output-dir TIMA_model_input/NYC
```

`--cbg-context` is a table of neighborhood attributes, not a resident file. The supplied NYC table also fixes the demographic composition used to describe each destination neighborhood. The resident demographics themselves are generated from the ACS input. For another city, supply its tables or initialize from the source archives.

## Initialize from source archives

Download the [2019 SafeGraph Open Census ACS release](https://docs.safegraph.com/docs/open-census-data) and the [urban sustainability dataset](https://doi.org/10.6084/m9.figshare.23936787.v1). Use the urban source's exact city name. The city key is the output filename suffix.

```bash
python -m agent_initialization.initialize_agents \
  --acs-source /path/to/safegraph_open_census_data_2019.tar.gz \
  --urban-source /path/to/urban_sustainability.zip \
  --city-name "Orlando city" --city-key Orlando --year 2019 \
  --size 10 --workers 4 --output-dir TIMA_model_input/Orlando
```

Archive mode extracts the city ACS counts, context, centroid and boundary tables. Use `--cbg-list` for a specified subset. With no prepared neighborhood profile input, destination neighborhood composition is aggregated from the generated residents. The initializer writes a resident census CSV, `agent_profiles_<city>.json` and `cbg_profiles_<city>.json`. Point `paths.agent_profiles` and `paths.cbg_profiles` at these files.

## Extract CBG boundaries

```bash
python -m agent_initialization.extract_cbg_data --boundaries-only \
  --urban-source /path/to/urban_sustainability.zip \
  --city-name "New York city" --year 2019 --output-dir TIMA_model_input/NYC
```
