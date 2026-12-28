"""The notes that a release gets on GitHub, from `scripts/github_release.py`."""

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parents[2] / "scripts"))
import github_release

CHANGELOG = """# Changelog

## Python

### 0.1.0

Python is stable.

- A second line.

### 0.1.0a2

The second one.

### 0.1.0a1

The first one.

## TypeScript

### 0.1.0

TypeScript is stable.

### 0.1.0-alpha.1

The first one.
"""


@pytest.fixture
def git(tmp_path: Path) -> Callable[..., None]:
    def run(*arguments: str) -> None:
        settings = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *settings, *arguments], cwd=tmp_path, check=True, capture_output=True)

    run("init")
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG)
    for folder in ("python", "js"):
        (tmp_path / folder).mkdir()
    return run


@pytest.fixture
def commit(tmp_path: Path, git: Callable[..., None]) -> Callable[..., None]:
    def run(title: str, python: str | None = None, js: str | None = None) -> None:
        if python:
            (tmp_path / "python/pyproject.toml").write_text(f'[project]\nversion = "{python}"\n# {title}')
        if js:
            (tmp_path / "js/package.json").write_text(json.dumps({"version": js, "title": title}))
        git("add", ".")
        git("commit", "--allow-empty", "-m", title, "-m", "This text isn't in the notes")

    return run


def test_notes_have_the_commits_of_that_folder_since_the_last_release(tmp_path, git, commit):
    commit("chore: Release both", python="0.1.0a1", js="0.1.0-alpha.1")
    assert github_release.describe("python", tmp_path) == ("python-v0.1.0a1", "Python 0.1.0a1", "The first one.", True)
    git("tag", "python-v0.1.0a1")
    git("tag", "js-v0.1.0-alpha.1")
    commit("fix(python): One (#1)", python="0.1.0a2")
    git("tag", "python-v0.1.0a2")  # TypeScript leaves this one out
    commit("fix(js): Two (#2)", js="0.1.0-alpha.1")
    commit("chore(docs): Three (#3)")
    commit("chore: Bump @types/node, and release both (#4)", python="0.1.0", js="0.1.0")

    python, js = (github_release.describe(package, tmp_path) for package in ("python", "js"))
    assert (python.tag, python.title, python.prerelease) == ("python-v0.1.0", "Python 0.1.0", False)
    assert python.notes == (
        "Python is stable.\n\n- A second line.\n\n### Commits in `python/` since `python-v0.1.0a2`\n\n"
        "- chore: Bump @\u200btypes/node, and release both (#4)"
    )
    assert (js.tag, js.title) == ("js-v0.1.0", "TypeScript 0.1.0")
    assert js.notes == (
        "TypeScript is stable.\n\n### Commits in `js/` since `js-v0.1.0-alpha.1`\n\n"
        "- chore: Bump @\u200btypes/node, and release both (#4)\n- fix(js): Two (#2)"
    )

    git("tag", "python-v0.1.0")  # the job can run again after this
    assert github_release.describe("python", tmp_path) == python


@pytest.mark.parametrize("version", ["0.1.0-alpha.2", "0.1.0a2"])  # not there, and only there for Python
def test_a_version_without_a_changelog_is_refused(tmp_path, commit, version):
    commit("chore: Release", js=version)
    with pytest.raises(SystemExit, match=f'CHANGELOG.md says nothing about {version} under "TypeScript"'):
        github_release.describe("js", tmp_path)
