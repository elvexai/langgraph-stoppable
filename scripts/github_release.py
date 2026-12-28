"""Creates the tag and the GitHub release of a package, for the version that is in the code.

    python3 scripts/github_release.py python             only shows them
    python3 scripts/github_release.py js --create        creates them, if they aren't there yet

The notes are the text from CHANGELOG.md, and below it the commits that changed the folder of that package since its
last release. release.yml runs this after publishing.
"""

import argparse
import json
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Literal, NamedTuple, get_args

Package = Literal["python", "js"]  # also the name of the folder, and how the tags begin
LANGUAGES: dict[Package, str] = {"python": "Python", "js": "TypeScript"}
ROOT = Path(__file__).parents[1]


class Release(NamedTuple):
    tag: str
    title: str
    notes: str
    prerelease: bool


def describe(package: Package, root: Path = ROOT) -> Release:
    if package == "python":
        version = tomllib.loads((root / "python/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    else:
        version = json.loads((root / "js/package.json").read_text(encoding="utf-8"))["version"]
    language, tag = LANGUAGES[package], f"{package}-v{version}"
    notes = changes((root / "CHANGELOG.md").read_text(encoding="utf-8"), language, version)
    if last := last_tag(package, tag, root):
        # Titles can have names like @types/node in them. The invisible space keeps GitHub from notifying somebody
        titles = git(root, "log", "--format=%s", f"{last}..HEAD", "--", package).replace("@", "@\u200b").splitlines()
        commits = "\n".join(f"- {title}" for title in titles) or "- None"
        notes += f"\n\n### Commits in `{package}/` since `{last}`\n\n{commits}"
    return Release(tag, f"{language} {version}", notes, prerelease=re.search("[a-z]", version) is not None)


def changes(changelog: str, language: str, version: str) -> str:
    """What CHANGELOG.md says about this version."""
    language_part = re.search(rf"^## {language}\n(.*?)(?=^## |\Z)", changelog, re.M | re.S)
    part = language_part and re.search(rf"^### {re.escape(version)}\n(.*?)(?=^### |\Z)", language_part[1], re.M | re.S)
    if not part or not part[1].strip():
        raise SystemExit(f'CHANGELOG.md says nothing about {version} under "{language}"')
    return part[1].strip()


def last_tag(package: Package, new: str, root: Path) -> str | None:
    """The closest one in the history. `new` can be there already."""
    command = ["git", "describe", "--tags", "--abbrev=0", f"--match={package}-v*", f"--exclude={new}"]
    found = subprocess.run(command, cwd=root, capture_output=True, text=True)
    return found.stdout.strip() or None  # it fails if there is none


def git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def create(release: Release) -> None:
    # When one of the packages couldn't be published, the job runs again for both
    if subprocess.run(["gh", "release", "view", release.tag], cwd=ROOT, capture_output=True).returncode == 0:
        print(f"{release.tag} is there already")
        return
    command = ["gh", "release", "create", release.tag, "--target", git(ROOT, "rev-parse", "HEAD")]
    command += ["--title", release.title, "--notes-file", "-", *(["--prerelease"] if release.prerelease else [])]
    subprocess.run(command, cwd=ROOT, check=True, input=release.notes, text=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", choices=get_args(Package))
    parser.add_argument("--create", action="store_true")
    arguments = parser.parse_args()
    release = describe(arguments.package)
    if arguments.create:
        create(release)
    else:
        print(f"{release.title} ({release.tag}{', pre-release' if release.prerelease else ''})\n\n{release.notes}")
