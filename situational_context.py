import copy
import json
import re
from pathlib import Path

from agent_initialization.demographics import education_level, income_level

CONTEXTS = Path(__file__).resolve().parent / "contexts"
TASKS = ("interest", "preference", "dynamics")
POI_CATEGORIES = [
    "Wholesale & Retail Trade, Transportation and Warehousing", "Others",
    "Educational Services", "Health Care and Social Assistance",
    "Arts, Entertainment, and Recreation", "Accommodation and Food Services",
]


def configure_context(config):
    source = config.get("situational_context", {}).get("file")
    if not source or "_context" in config:
        return config
    config = copy.deepcopy(config)
    source = Path(source)
    context = json.loads(source.read_text(encoding="utf-8"))
    name = context.get("name", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid context name.")
    prefix = context.get("cbg_prefix") or ""
    if not isinstance(prefix, str) or (prefix and not re.fullmatch(r"[0-9]{1,12}", prefix)):
        raise ValueError("cbg_prefix must be a digit string, empty, or null.")
    if context.get("destination_scope") not in ("city", "origin"):
        raise ValueError("destination_scope must be city or origin.")
    interval = context.get("event_steps_0_based")
    mode = context.setdefault("event_mode", "whole_week" if interval is None else "continuous")
    if mode not in (("whole_week",) if interval is None else ("splice", "continuous")):
        raise ValueError("Use whole_week for a full-week event, or splice or continuous for a window.")
    if interval is not None:
        steps = config["simulation"]["num_steps"]
        if (steps != context.get("week_steps") or not isinstance(interval, list) or len(interval) != 2
                or any(type(i) is not int for i in interval) or not 0 <= interval[0] <= interval[1] < steps):
            raise ValueError("The event window must fit its specified simulation week.")
    context["templates"] = {t: (source.parent / f"{t}.txt").read_text(encoding="utf-8") for t in TASKS}
    paths = config["paths"]
    regular = Path(paths["policy_functions"])
    paths["regular_policy_functions"] = str(regular)
    paths["policy_functions"] = str(regular.parent / "contexts" / name / regular.name)
    paths["output_dir"] = str(Path(paths["output_dir"]) / config["simulation"]["city_name"] / "contexts" / name)
    if config.get("evaluation", {}).get("hotspot_output"):
        output = Path(config["evaluation"]["hotspot_output"])
        config["evaluation"]["hotspot_output"] = str(Path(paths["output_dir"]) / output.name)
    config["_context"] = context
    return config


def templates_for(context=None, infer_alpha=False):
    if context is not None:
        return context["templates"]
    return {task: (CONTEXTS / "regular" / (("dynamics_alpha" if task == "dynamics" and infer_alpha else task)
                                          + ".txt")).read_text(encoding="utf-8") for task in TASKS}


def render_prompts(templates, profile, home_poi_probs):
    values = {**profile, "edu": education_level(profile), "income": income_level(profile), "vibe": home_poi_probs}
    return tuple(re.sub(r"<<(\w+)>>", lambda m: str(values[m[1]]), templates[task]) for task in TASKS)


def context_cbg_prefix(config):
    return config.get("_context", {}).get("cbg_prefix") or ""


def filter_context_profiles(profiles, field, config):
    prefix = context_cbg_prefix(config)
    return [p for p in profiles if str(p[field]).startswith(prefix)] if prefix else profiles
