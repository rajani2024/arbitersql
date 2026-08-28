"""
Central loader for tunable thresholds.

Core application code (schema_integrity.py, schema_retriever.py, etc.)
reads threshold values through get_threshold() rather than hardcoding
them as module-level constants. The actual values live in
config/guardrail_thresholds.json, which is generated/overwritten by the
tuning scripts in scripts/tune_*.py against labeled examples in
eval_data/.

To retune for real-world data: replace the relevant eval_data/*.json
file with real, labeled examples, rerun the corresponding tuning script,
and the config updates automatically. No code changes needed anywhere
that calls get_threshold() -- that's the whole point of this indirection.
"""

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).parent.parent / "config" / "guardrail_thresholds.json"


def load_thresholds() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def get_threshold(component: str, key: str, default=None):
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
    """Used by tuning scripts to persist newly-evaluated threshold values."""
    thresholds = load_thresholds()
    thresholds[component] = {**values, "_tuned_from": tuned_from}
    with open(CONFIG_PATH, "w") as f:
        json.dump(thresholds, f, indent=2)


if __name__ == "__main__":
    print(f"Reading config from: {CONFIG_PATH}")
    print(json.dumps(load_thresholds(), indent=2))
