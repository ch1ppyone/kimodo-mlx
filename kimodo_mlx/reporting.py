"""Keep benchmark fixtures read-only and compare new results with the shipped data."""

import json
import math
from pathlib import Path


def differences(before, after, key=""):
    """Report changed fields with signed deltas and explicit structural differences."""
    if isinstance(before, dict) and isinstance(after, dict):
        for k in sorted(before.keys() | after.keys()):
            field = f"{key}.{k}" if key else k
            if k not in before or k not in after:
                yield {"field": field, "change": "added" if k in after else "missing"}
            else:
                yield from differences(before[k], after[k], field)
    elif isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            yield {"field": key, "lengths": [len(before), len(after)]}
        for i, (a, b) in enumerate(zip(before, after)):
            yield from differences(a, b, f"{key}[{i}]")
    elif before != after or isinstance(before, bool) != isinstance(after, bool):
        row = {"field": key, "reference": before, "current": after}
        if type(before) in (float, int) and type(after) in (float, int):
            delta = after - before
            if math.isfinite(delta):
                row["delta"] = delta
        yield row


def write_report(name, data):
    return save_measurement(Path("outputs/reports") / name, data)


def save_measurement(output, data):
    """CLI paths may be customized. Never replace a file under the reference directory."""
    output = Path(output)
    reference = Path("reports") / output.name
    if output.resolve().is_relative_to(reference.parent.resolve()):
        raise ValueError("reports/ contains reference data. Choose a path under outputs/ instead.")
    output.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(data, indent=2, allow_nan=False)
    output.write_text(text + "\n")
    if reference.is_file():
        changes = list(differences(json.loads(reference.read_text()), json.loads(text)))
        sidecar = output.with_name(output.name + ".diff.json")
        sidecar.write_text(
            json.dumps({"reference": str(reference), "changes": changes}, indent=2, allow_nan=False) + "\n"
        )
    return output
