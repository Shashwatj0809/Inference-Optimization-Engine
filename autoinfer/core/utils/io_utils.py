import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


def save_results(payload: Dict[str, Any], output_dir: str,
                 prefix: str = "run") -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"{prefix}_{ts}.json")
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    return filepath


def load_results(filepath: str) -> Dict[str, Any]:
    with open(filepath, encoding="utf-8") as fh:
        return json.load(fh)


def load_test_data(filepath: str) -> List[Dict]:
    """
    Load inference test data from a JSON file.
    Supported formats:
      - List of {"input": ..., "expected_output": ...} dicts
      - {"inputs": [...], "labels": [...]} dict
    """
    with open(filepath, encoding="utf-8") as fh:
        raw = json.load(fh)

    if isinstance(raw, list):
        return raw

    if isinstance(raw, dict) and "inputs" in raw and "labels" in raw:
        return [
            {"input": inp, "expected_output": lbl}
            for inp, lbl in zip(raw["inputs"], raw["labels"])
        ]

    raise ValueError(
        f"Unrecognised test data format in {filepath}. "
        "Expected a list of {{input, expected_output}} dicts or "
        "{{inputs, labels}} dict."
    )


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):          # numpy arrays / scalars
        return obj.tolist()
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")
