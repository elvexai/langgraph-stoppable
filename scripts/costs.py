"""Shows how many tokens the integration tests used, and what that cost. The tests write the file that this reads.

python scripts/costs.py                      # the last run of each language on this computer
python scripts/costs.py path/to/usage.jsonl  # another one
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
PRICES = {m["model"]: m for m in json.loads(Path(__file__).with_name("models.json").read_text()).values()}


def report(file: Path) -> str:
    """In Markdown, so that it also looks good in the summary of a CI run."""
    used: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for line in file.read_text().splitlines():
        entry = json.loads(line)
        used[entry.pop("provider"), entry.pop("model")].update(entry)
    lines = [f"### What {file.resolve().parent.name} used", ""]
    lines += ["| Provider | Model | Replies | Not counted | Input tokens | Output tokens | Cost |"]
    lines += ["|---|---|--:|--:|--:|--:|--:|"]
    total, unknown = 0.0, False
    for (provider, model), n in sorted(used.items()):
        cost = None
        if price := PRICES.get(model):
            cost = (
                (n["input"] - n["cached"]) * price["input"]
                + n["cached"] * price["cache_read"]
                + n["output"] * price["output"]
            ) / 1_000_000
            total += cost
        unknown |= cost is None
        shown = "?" if cost is None else f"${cost:.4f}"
        missing = n["started"] - n["ended"]
        numbers = f"{n['started']} | {missing} | {n['input']:,} | {n['output']:,} | {shown}"
        lines.append(f"| {provider} | {model} | {numbers} |")
    lines += [
        "",
        f"**At least ${total:.4f}.** Nobody says what a reply used if it was cut off, so it's a bit more.",
    ]
    if unknown:
        lines.append("Models that aren't in `scripts/models.json` have no price here.")
    return "\n".join([*lines, ""])


if __name__ == "__main__":
    given = [Path(arg) for arg in sys.argv[1:]]
    found = given or [file for file in (ROOT / "python/usage.jsonl", ROOT / "js/usage.jsonl") if file.exists()]
    if not found:
        sys.exit("Nothing yet. Run the integration tests first.")
    print("\n".join(report(file) for file in found))
