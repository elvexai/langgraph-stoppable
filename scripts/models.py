"""Which models the integration tests use: from each lab the newest one that isn't too expensive.

    python3 scripts/models.py            # brings models.json up to date
    python3 scripts/models.py --check    # only fails if a newer one is out, or a price has changed

https://models.dev is a public list with release dates and prices, and needs no key. The result is saved in a file, so
that a release never changes the model by itself.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

FILE = Path(__file__).with_name("models.json")
# Our name, the lab, and how much thinking the tests ask for
USES = {
    "anthropic": ("anthropic", "low"),
    "openai": ("openai", "low"),
    "openai-completions": ("openai", "none"),  # tools only work there without thinking
    "gemini": ("google", "low"),
}
MOST = 10  # dollars for a million output tokens. The biggest models cost more, and stop no differently


def newest(models: dict, effort: str) -> dict:
    """The newest that calls tools and thinks. Not a variant such as "-healthcare", and no name that moves."""
    fits = [
        m
        for m in models.values()
        if m.get("tool_call") and m.get("reasoning") and not m.get("status")
        if m["modalities"]["output"] == ["text"] and 0 < m.get("cost", {}).get("output", 0) <= MOST
    ]
    families = {m["id"]: m.get("family") for m in models.values()}
    fits = [m for m in fits if any(effort in o.get("values", []) for o in m.get("reasoning_options", []))]
    variant = re.compile(r"(.+)-[a-z]+")
    fits = [
        m
        for m in fits
        if not m["id"].endswith("-latest")
        if not ((v := variant.fullmatch(m["id"])) and m.get("family") and families.get(v[1]) == m["family"])
    ]
    best = max(fits, key=lambda m: (m["release_date"], m["cost"]["output"], m["id"]))
    return {
        "model": best["id"],
        "released": best["release_date"],
        **{k: best["cost"][k] for k in ("input", "output", "cache_read")},
    }


def main() -> None:
    request = urllib.request.Request("https://models.dev/api.json", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        everything = json.load(response)
    now = {name: newest(everything[lab]["models"], effort) for name, (lab, effort) in USES.items()}
    before = json.loads(FILE.read_text()) if FILE.exists() else {}
    for name, model in now.items():
        print(f"{name}: {model}" + ("" if before.get(name) == model else f"  <- was {before.get(name)}"))
    if now == before:
        return
    if "--check" in sys.argv:
        sys.exit("scripts/models.json is out of date. Run python3 scripts/models.py, and then the integration tests.")
    FILE.write_text(json.dumps(now, indent=2) + "\n")


if __name__ == "__main__":
    main()
