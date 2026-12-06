import argparse
import json
from pathlib import Path

import pandas as pd

from agent_initialization.extract_cbg_data import CBG, normalize_cbgs, prepare_inputs
from agent_initialization.roster import generate, PERSON, CONTEXT
from agent_initialization.demographics import assign_city_labels


def save_profiles(records, path):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(records, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description='Initialize TIMA agents from downloaded archives or prepared city tables.')
    parser.add_argument("--acs-source", help="Open Census TAR.GZ or extracted directory")
    parser.add_argument("--urban-source", help="Urban sustainability ZIP or extracted directory")
    parser.add_argument("--city-name", help="Exact dataset name, e.g. New York city")
    parser.add_argument("--city-key", required=True, help="Output filename suffix, e.g. NYC")
    parser.add_argument("--cbg-list", help="Optional CSV selecting CBGs within the named city")
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--census-table", help="Previously extracted ACS CSV")
    parser.add_argument("--context-table", help="Previously integrated CBG context CSV")
    parser.add_argument("--size", "--agents-per-cbg", type=int, default=10,
                        help="Positive integer; citywide average agents per CBG (default: 10)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cbg-context", help="Optional prepared neighborhood profiles (JSON)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size must be a positive integer.")
    if not args.city_key or any(c in args.city_key for c in "/\\") or args.city_key in (".", ".."):
        parser.error("city-key must be a filename suffix, not a path.")
    if args.workers < 1:
        parser.error("workers must be positive.")
    prepared = args.census_table is not None or args.context_table is not None
    if prepared:
        if not (args.census_table and args.context_table):
            parser.error("Supply both --census-table and --context-table.")
        if args.acs_source or args.urban_source or args.cbg_list:
            parser.error("Choose either raw sources or prepared tables.")
        census = pd.read_csv(args.census_table, dtype={CBG: str})
        context = pd.read_csv(args.context_table, dtype={CBG: str})
        census[CBG] = normalize_cbgs(census[CBG])
        context[CBG] = normalize_cbgs(context[CBG])
    else:
        if not (args.acs_source and args.urban_source and args.city_name):
            parser.error("Raw mode requires --acs-source, --urban-source, and --city-name.")
        census, context = prepare_inputs(args.acs_source, args.urban_source, args.city_name,
                                         args.output_dir, args.year, args.cbg_list)
    if set(census[CBG]) != set(context[CBG]):
        raise ValueError("Census and context tables must cover the same CBGs.")
    context = assign_city_labels(context)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if context[CBG].duplicated().any():
        raise ValueError("Context contains duplicate CBGs.")
    neighborhoods = context.to_dict("records")
    if args.cbg_context:
        with open(args.cbg_context, encoding="utf-8") as f:
            neighborhoods = json.load(f)
        by_home = {c[CBG]: c for c in neighborhoods}
        if set(by_home) != set(context[CBG]) or len(by_home) != len(neighborhoods):
            raise ValueError("Neighborhood profiles and census inputs must cover identical CBGs.")
        for row in context.to_dict("records"):
            if any(by_home[row[CBG]][k] != row[k] for k in CONTEXT if k in row):
                raise ValueError("Neighborhood labels and population context differ.")
    residents = list(generate(census, neighborhoods, args.size, args.workers))
    agents = pd.DataFrame(residents)
    agents[["id", *PERSON, "CBG"]].rename(columns={"CBG": CBG}).to_csv(
        output / f"{args.city_key}_agent_census.csv", index=False)
    if not args.cbg_context:
        neighborhoods = []
        for home, group in agents.groupby("CBG", sort=True):
            c = {CBG: home, **{k: group[k].iloc[0].item() if hasattr(group[k].iloc[0], "item")
                               else group[k].iloc[0] for k in CONTEXT if k in group}}
            for k, name in (("sex", "sex"), ("age_group", "age"), ("race", "race")):
                c[f"{name}_distribution"] = group[k].value_counts(normalize=True).to_dict()
            c["industry_counts"] = group.industry.value_counts().to_dict()
            neighborhoods.append(c)
    agent_path = output / f"agent_profiles_{args.city_key}.json"
    cbg_path = output / f"cbg_profiles_{args.city_key}.json"
    save_profiles(residents, agent_path)
    save_profiles(neighborhoods, cbg_path)
    print(f"Created {len(agents)} agents in {len(census)} CBGs.")
    print("Set these entries under paths in config.yaml:")
    print(f"  agent_profiles: {agent_path.resolve()}")
    print(f"  cbg_profiles: {cbg_path.resolve()}")
    if not prepared:
        print(f"  cbg_geo_data: {(output / 'cbg_geographic_data.csv').resolve()}")


if __name__ == "__main__":
    main()
