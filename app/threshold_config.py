"""
Central loader for the guardrail system's tunable thresholds. Core
application code (schema_integrity.py, schema_retriever.py and others)
reads threshold values through get_threshold() instead of hardcoding
them, so the numbers can be retuned without touching code. The values
live in config/guardrail_thresholds.json, which the tuning scripts in
scripts/tune_*.py generate by evaluating labeled examples in eval_data/;
retuning is a matter of replacing those example files, rerunning the
tuning script, and letting this loader pick up the new config.
"""

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).parent.parent / "config" / "guardrail_thresholds.json"


def load_thresholds() -> dict:
    """Read and parse the full threshold config file.

    Returns
    -------
    dict
        The parsed contents of config/guardrail_thresholds.json, keyed by
        component name.

    Example
    -------
    >>> load_thresholds()
    {'schema_integrity': {'min_similarity': 0.62, '_tuned_from': '...'}, ...}
    """
    with open(CONFIG_PATH) as f:
        return json.load(f)


def get_threshold(component: str, key: str, default=None):
    """Look up a single threshold value for a component.

    Parameters
    ----------
    component : str (required)
        The component section in the config, e.g. ``"schema_integrity"``.
    key : str (required)
        The threshold name within that section, e.g. ``"min_similarity"``.
    default : optional (default None)
        Value to return when the key is absent. If left as ``None`` and
        the key is missing, a ``KeyError`` is raised instead.

    Returns
    -------
    The configured threshold value, or ``default`` when the key is absent
    and a non-``None`` default was given.

    Example
    -------
    >>> get_threshold("schema_integrity", "min_similarity", default=0.6)
    0.62
    """
    thresholds = load_thresholds()
    component_config = thresholds.get(component, {})
    if key not in component_config:
        if default is not None:
            return default
        raise KeyError(
            f"No threshold '{key}' found for component '{component}' in "
            f"{CONFIG_PATH}, and no default was provided."
        )
    return component_config[key]


def write_thresholds(component: str, values: dict, tuned_from: str):
    """Persist a newly evaluated set of threshold values for one
    component, replacing that component's existing section.

    Parameters
    ----------
    component : str (required)
        The component section to write, e.g. ``"schema_integrity"``.
    values : dict (required)
        The threshold names and values for that component.
    tuned_from : str (required)
        Provenance label recorded as ``_tuned_from`` alongside the
        values, e.g. the eval-data file the tuning ran against.

    Returns
    -------
    None
        Rewrites config/guardrail_thresholds.json in place.

    Example
    -------
    >>> write_thresholds("schema_integrity", {"min_similarity": 0.62},
    ...                  "eval_data/schema_integrity_examples.json")
    """
    thresholds = load_thresholds()
    thresholds[component] = {**values, "_tuned_from": tuned_from}
    with open(CONFIG_PATH, "w") as f:
        json.dump(thresholds, f, indent=2)


if __name__ == "__main__":
    print(f"Reading config from: {CONFIG_PATH}")
    print(json.dumps(load_thresholds(), indent=2))
