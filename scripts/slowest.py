"""Shows which tests take the most time. Each test run of Python or TypeScript writes the file that this reads.

python scripts/slowest.py                   # the last run of each language on this computer
python scripts/slowest.py path/to/junit.xml # another one, such as the artifact `test-times-python` of a CI run
"""

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent.parent
MANY = 15


def report(file: Path) -> str:
    """In Markdown, so that it also looks good in the summary of a CI run."""
    tests: list[tuple[float, str, str]] = []
    files: dict[str, list[float]] = defaultdict(list)
    for case in ET.parse(file).iter("testcase"):
        if case.find("skipped") is not None:
            continue
        where, seconds = case.get("classname", "").removeprefix("tests."), float(case.get("time", 0))
        tests.append((seconds, where, case.get("name", "")))
        files[where].append(seconds)
    total = sum(seconds for seconds, _, _ in tests)
    lines = [f"### {file}", "", f"{len(tests)} tests, {total:.0f} s if they ran one after another.", ""]
    lines += ["| File | Tests | Seconds | Share |", "|---|--:|--:|--:|"]
    for where, times in sorted(files.items(), key=lambda it: -sum(it[1])):
        lines.append(f"| {where} | {len(times)} | {sum(times):.1f} | {sum(times) / (total or 1):.0%} |")
    lines += ["", "| Slowest tests | Seconds |", "|---|--:|"]
    lines += [f"| {where}: {name} | {seconds:.1f} |" for seconds, where, name in sorted(tests, reverse=True)[:MANY]]
    return "\n".join([*lines, ""])


if __name__ == "__main__":
    given = [Path(arg) for arg in sys.argv[1:]]
    found = given or [file for file in (ROOT / "python/junit.xml", ROOT / "js/junit.xml") if file.exists()]
    if not found:
        sys.exit("No times yet. Run the tests first.")
    print("\n".join(report(file) for file in found))
