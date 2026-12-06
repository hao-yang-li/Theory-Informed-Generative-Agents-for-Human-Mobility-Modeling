"""Infer and cache one set of behavioral parameters per resident type."""
import argparse
import ast
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import math
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

import yaml

from agent_initialization.demographics import education_level, income_level
from situational_context import (
    configure_context, filter_context_profiles, render_prompts, templates_for,
)
from utils import LLM, generation_settings

KEY_FIELDS = ("sex", "age_group", "race", "industry")
AXES = {"income": {"Low", "Medium", "High"}, "race": {"White", "Black", "Other"}}


def get_agent_type_key(profile):
    return tuple(str(profile[f]) for f in KEY_FIELDS) + (education_level(profile), income_level(profile))


def industry_category(industry):
    s = industry.lower()
    if any(word in s for word in ("wholesale", "retail", "transportation", "warehousing")):
        return 0
    if any(word in s for word in ("educational", "health", "social assistance")):
        return 3 if "health" in s else 2
    if any(word in s for word in ("accommodation", "food services")):
        return 5
    if any(word in s for word in ("arts", "entertainment", "recreation")):
        return 4
    return 1


def home_context(counts):
    values = [0.] * 6
    for sector, count in counts.items():
        values[industry_category(sector)] += number(count, "industry count")
    total = sum(values)
    return [v / total for v in values] if total else [1 / 6] * 6


def number(value, label, maximum=None, positive=False):
    if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
            or (positive and value == 0) or (maximum is not None and value > maximum)):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def six(values, label, maximum=None):
    if not isinstance(values, list) or len(values) != 6:
        raise ValueError(f"{label} must contain six numbers.")
    return [number(v, label, maximum) for v in values]


def affinity(value):
    if not isinstance(value, dict) or set(value) != AXES.keys():
        raise ValueError("cbg_preferences must contain income and race.")
    for axis, levels in AXES.items():
        if not isinstance(value[axis], dict) or set(value[axis]) != levels:
            raise ValueError(f"Unexpected {axis} levels.")
        for v in value[axis].values():
            if number(v, axis, 1.5) < 0.5:
                raise ValueError(f"{axis} weights must be in [0.5, 1.5].")
    return value


def literal_assignment(stmt):
    if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)):
        raise ValueError("Expected a literal variable assignment.")
    return stmt.targets[0].id, ast.literal_eval(stmt.value)


def parse_reply(text, names):
    if not isinstance(text, str):
        raise ValueError("Expected a text response.")
    fenced = re.fullmatch(r"\s*```(?:python)?[ \t]*\n(.*?)\n?[ \t]*```\s*", text, re.S | re.I)
    tree = ast.parse((fenced[1] if fenced else text).strip())
    assignments = {}
    for node in tree.body:
        name, value = literal_assignment(node)
        if name not in names or name in assignments:
            raise ValueError(f"Unexpected or repeated assignment: {name}")
        assignments[name] = value
    if assignments.keys() != set(names):
        raise ValueError(f"Expected assignments: {', '.join(names)}.")
    return assignments


def parameters_from_record(data, require_alpha=False):
    event = "alpha_multiplier" in data
    result = dict(scores=six(data["scores"], "scores", None if event else 1),
                  probs=six(data["probs"], "probs", 1), cbg_preferences=affinity(data["cbg_preferences"]))
    if not any(result["scores"]):
        raise ValueError("At least one POI-category weight must be positive.")
    if require_alpha and "alpha" not in data:
        raise ValueError("The prior has no inferred profile alpha.")
    for name in ("alpha", "alpha_multiplier"):
        if name in data:
            result[name] = number(data[name], name, positive=True)
    return result


def infer_one(key, profile, vibe, templates, client, infer_alpha=False, regular=None):
    p1, p2, p3 = render_prompts(templates, profile, vibe)
    event = regular is not None
    name = "change" if event else "scores"
    weights = six(parse_reply(client.generate(p1), [name])[name], name, None if event else 1)
    prefs = affinity(parse_reply(client.generate(p2), ["cbg_preferences"])["cbg_preferences"])
    fields = ["exploration_probs"] + (["alpha_multiplier"] if infer_alpha or event else [])
    dynamics = parse_reply(client.generate(p3), fields)
    probs = six(dynamics["exploration_probs"], "exploration_probs", None if event else 1)
    result = {"agent_type_key": list(key), "home_poi_context": vibe, "cbg_preferences": prefs}
    if event:
        result.update(scores=[w * m for w, m in zip(regular["scores"], weights)],
                      probs=[min(1., p * m) for p, m in zip(regular["probs"], probs)],
                      alpha_multiplier=number(dynamics["alpha_multiplier"], "alpha_multiplier", positive=True),
                      regular_inputs={"scores": regular["scores"], "probs": regular["probs"]})
    else:
        result.update(scores=weights, probs=probs)
        if infer_alpha:
            result["alpha"] = 2.0 * number(dynamics["alpha_multiplier"], "alpha_multiplier", positive=True)
    parameters_from_record(result, require_alpha=infer_alpha and not event)
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    Path(f.name).replace(path)


def index_rows(rows):
    result = {}
    for row in rows:
        raw = row["agent_type_key"]
        if not isinstance(raw, list) or len(raw) != 6 or not all(isinstance(v, str) for v in raw):
            raise ValueError("Each prior requires a six-part agent_type_key.")
        key = tuple(raw)
        if key in result:
            raise ValueError(f"Duplicate prior for {key}.")
        result[key] = row
    return result


def local_client(config, secrets_file, settings):
    path = Path(secrets_file or config["llm_generation"].get("secrets_file", "secrets.yaml")).expanduser()
    if not path.is_file():
        raise ValueError("Supply a local key file via --secrets or llm_generation.secrets_file.")
    keys = yaml.safe_load(path.read_text(encoding="utf-8"))
    return LLM(settings, (keys or {}).get("api_keys", {}).get(settings["provider"]))


def infer(config, secrets_file=None):
    config = configure_context(config)
    paths = config["paths"]
    context = config.get("_context")
    settings = generation_settings(config)
    options = config.get("inference", {})
    alpha = options.get("infer_alpha", False)
    if type(alpha) is not bool:
        raise ValueError("inference.infer_alpha must be true or false.")
    templates = templates_for(context, alpha)
    out = Path(paths["policy_functions"])
    out.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"generation": settings, "infer_alpha": alpha if context is None else None,
                "city": config["simulation"]["city_name"], "templates": templates}
    meta = out.with_suffix(out.suffix + ".settings.json")
    progress = out.with_suffix(out.suffix + ".partial.jsonl")
    has_cache = out.exists() or (progress.exists() and progress.stat().st_size > 0)
    if has_cache and (not meta.exists() or read_json(meta) != metadata):
        raise ValueError(f"Cache settings do not match {out}. Choose a separate paths.policy_functions.")
    if context is not None:
        sidecar = out.parent / "context.json"
        if has_cache and sidecar.exists() and read_json(sidecar) != context:
            raise ValueError("Existing priors use a different event context.")
        if not sidecar.exists() and has_cache:
            raise ValueError("Missing event context for existing priors.")
    groups = defaultdict(list)
    for agent in filter_context_profiles(read_json(paths["agent_profiles"]), "CBG", config):
        groups[get_agent_type_key(agent)].append(agent)
    if not groups:
        raise ValueError("No agents in the selected origin region.")
    cbgs = {str(r["census_block_group"]): home_context(r["industry_counts"]) for r in read_json(paths["cbg_profiles"])}
    rng = random.Random(options.get("representative_seed", 42))
    representatives = {k: rng.choice(group) for k, group in groups.items()}
    regular = {}
    if context:
        basepath = Path(paths["regular_policy_functions"])
        if not basepath.is_file():
            raise ValueError("Generate regular-week priors before inferring event changes.")
        basemeta = basepath.with_suffix(basepath.suffix + ".settings.json")
        if basemeta.is_file():
            base_info = read_json(basemeta)
            if base_info["generation"] != settings or base_info["city"] != metadata["city"]:
                raise ValueError("Event and regular priors must use the same city and model settings.")
        regular = index_rows(read_json(basepath))
        if not representatives.keys() <= regular.keys():
            raise ValueError("Regular priors are missing one or more event resident types.")
    rows = index_rows(read_json(out)) if out.exists() else {}
    if progress.exists():
        with progress.open(encoding="utf-8") as f:
            rows.update(index_rows(json.loads(line) for line in f if line.strip()))
    jobs = []
    for key, profile in representatives.items():
        old = rows.get(key)
        base = parameters_from_record(regular[key]) if context else None
        vibe = regular[key].get("home_poi_context") if context else None
        if vibe is None:
            vibe = cbgs[str(profile["CBG"])]
        if old is not None:
            parameters_from_record(old, require_alpha=alpha and not context)
            if old.get("home_poi_context") != vibe:
                raise ValueError("Cached representative context differs. Choose another priors path.")
            if context and (not old.get("alpha_multiplier") or
                    old.get("regular_inputs") != {field: base[field] for field in ("scores", "probs")}):
                raise ValueError("Cached event priors use different regular parameters. Choose another priors path.")
            continue
        jobs.append((key, profile, vibe, base))
    if jobs:
        client = local_client(config, secrets_file, settings)
        workers = options.get("num_workers", config["simulation"].get("num_workers", 1))
        if type(workers) is not int or workers < 1:
            raise ValueError("num_workers must be a positive integer.")
        if not has_cache:
            write_json(meta, metadata)
            if context is not None:
                write_json(sidecar, context)
        remaining = iter(jobs)
        with progress.open("a", encoding="utf-8") as log, ThreadPoolExecutor(max_workers=workers) as pool:
            def submit():
                job = next(remaining, None)
                if job is None:
                    return None
                k, p, v, b = job
                return pool.submit(infer_one, k, p, v, templates, client, alpha, b)

            pending = {submit() for _ in range(min(workers, len(jobs)))}
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    row = future.result()
                    rows[tuple(row["agent_type_key"])] = row
                    log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    log.flush()
                    task = submit()
                    if task is not None:
                        pending.add(task)
    if jobs or progress.exists() or not out.exists():
        write_json(out, [rows[k] for k in sorted(rows)])
        progress.unlink(missing_ok=True)
    print(f"{len(representatives)} resident types available in {out}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--secrets", help="Local YAML file containing api_keys by provider")
    args = parser.parse_args()
    infer(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")), args.secrets)


if __name__ == "__main__":
    main()
