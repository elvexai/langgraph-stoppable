# Contributing

You need [uv](https://docs.astral.sh/uv/) for Python, and the current LTS of Node.js for TypeScript and the docs.

## Before you commit

This is optional. Git then runs the linters and formatters before each commit, which takes about a second, and they fix what they can:

```bash
uvx pre-commit install
```

It needs `npm ci --ignore-scripts` in `js/` once. If it changes a file, add that file and commit again. CI checks the same, so nothing gets lost without it.

## The tests that are free

CI runs these on every branch, with the same commands.

```bash
# Python, in python/
uv run pytest          # add -n 0 for a single test, which then starts faster
uv run ruff check .. && uv run ruff format --check .. && uv run ty check     # Ruff also checks docs/ and scripts/

# TypeScript, in js/
npm ci --ignore-scripts
npm test
npm run lint && npm run typecheck

# Docs, in docs/, after npm ci in js/
npm ci --ignore-scripts
npm start
```

Most of the time goes into random conversations, with stops, approvals and dying workers at any moment. A failure prints its seed.

| Variable | |
|---|---|
| `STOPPABLE_CONVERSATIONS=50` | How many conversations each random test plays. The default is 5. Use 50 or more after you change how stops, repairs or approvals work |
| `STOPPABLE_SEED=7` | Other conversations |
| `STOPPABLE_SAVERS=one` | Only in Python: play each kind of graph with one checkpointer instead of all. CI does this for a pull request, with another one in each run. The weekly run uses all |
| `STOPPABLE_POSTGRES="host=127.0.0.1 port=5432 user=postgres"` | Also with Postgres. In TypeScript, stops between real processes are only tested with it. Use a throwaway server |

### Which tests are slow?

Each run writes how long every test took to `python/junit.xml` or `js/junit.xml`. This shows the slowest tests, and the time for each file:

```bash
python3 scripts/slowest.py
```

In CI, the same tables are on the summary page of the run. The files are there too, as the artifacts `test-times-python` and `test-times-typescript`.

### Versions

We only test the newest: Python 3.14 and the current LTS of Node.js, with the versions in `uv.lock` and `package-lock.json`. Once a week, [`latest.yml`](.github/workflows/latest.yml) runs the tests of both languages with the newest releases of that day.

If `test_contracts.py` or `contracts.test.ts` fails after an upgrade, LangGraph has changed something that this package needs.

## The integration tests

They stop real models of Anthropic, OpenAI and Gemini, and check that each accepts the conversation afterwards. **They cost money**, at most
about $2.50 for each language if every reply gets as long as it can, and usually far less. So they never run by themselves, also when you have keys in your shell. CI runs them only for a release.

```bash
cp .env.sample .env     # then fill in your keys. A provider without a key is skipped

cd python && uv run --env-file ../.env pytest -m integration -n 5     # Python
cd js && npm run test:integration                                     # TypeScript
```

If your `.env` has 1Password references instead of keys, let `op` put them in:

```bash
cd python && op run --env-file ../.env -- uv run pytest -m integration -n 5
cd js && op run --env-file ../.env -- npm run test:integration
```

At the end, they show how many tokens they used and what that cost. On GitHub, it's on the page of the run. Replies that were cut off are not in
it, because then the providers don't say what they used.

**The models** are in [`scripts/models.json`](scripts/models.json): from each lab the newest one that costs at most $10 for a million output tokens.
`python3 scripts/models.py` brings them up to date. That's part of [preparing a release](#releases).

Models and prices come from [models.dev](https://models.dev). To try another model once, set `STOPPABLE_ANTHROPIC_MODEL`,
`STOPPABLE_OPENAI_MODEL` or `STOPPABLE_GEMINI_MODEL`.

## Pull requests

- **The title starts with what kind of change it is:** `chore:`, `fix:`, `bug:`, `improvement:` or `feature:`, preferably with the area, such as `fix(python): Keep the last word after a stop`. It becomes the commit on `main`. [Which type to use](#the-title) is below.
- **A fix comes with a test** that fails without it.
- **Both languages behave the same.** If one can't, [`limitations.mdx`](docs/content/limitations.mdx) says why.
- **Texts that the model reads, marks and message ids stay as they are.** They are saved in people's databases, so a change breaks old conversations.
- **[`CHANGELOG.md`](CHANGELOG.md) has a line** for what users notice.

[`docs/design.md`](docs/design.md) explains why the packages are built the way they are.

[`ci.yml`](.github/workflows/ci.yml) runs everything that is free, also for forks. To merge, the checks `ok` and `title` have to pass, the branch has to be up to date with `main`, and all comments have to be resolved. Each pull request becomes one commit.

Copilot can review a pull request, too.
[`copilot-instructions.md`](.github/copilot-instructions.md) says what it looks for, and
[`copilot-setup-steps.yml`](.github/workflows/copilot-setup-steps.yml) installs what it needs to run the tests.

### The title

| Type | When | Example |
|---|---|---|
| `feature` | People who use the packages can do something new | `feature(js): Stop a run from another process` |
| `improvement` | Something that the packages already do gets better, such as faster, clearer or easier to use | `improvement(python): Save a stopped reply faster` |
| `fix` | The packages did something wrong, and now they don't | `fix(python): Keep the last word after a stop` |
| `bug` | The same as `fix`. Prefer `fix` | `bug(js): Keep the last word after a stop` |
| `chore` | Everything that doesn't change what the packages do: tests, CI, tooling, dependencies for development, releases and docs | `chore(ci): Repair the weekly run` |

- **Would somebody who installs the package notice a difference?** If not, it's a `chore`, also when it repairs something, such as a broken test or workflow.
- **If a pull request does several things,** use the type of the most important one for users: `feature`, then `fix`, then `improvement`, then `chore`.

The area is optional, but it helps. The usual ones are `python`, `js`, `docs` and `ci`. Any other name works too, in lowercase and without spaces.

### Set up once

This is done already. It's here for somebody with admin rights who has to do it again:

```bash
# The rules above for `main`. The tags of releases stay where they are
gh api repos/{owner}/{repo}/rulesets --input .github/rulesets/main.json
gh api repos/{owner}/{repo}/rulesets --input .github/rulesets/releases.json
# Only actions that are pinned to a commit
gh api -X PUT repos/{owner}/{repo}/actions/permissions -F enabled=true -f allowed_actions=all -F sha_pinning_required=true
# Each pull request becomes one commit, with its title
gh api -X PATCH repos/{owner}/{repo} -F allow_merge_commit=false -F allow_rebase_merge=false -F delete_branch_on_merge=true -f squash_merge_commit_title=PR_TITLE -f squash_merge_commit_message=COMMIT_MESSAGES
```

GitHub only offers the rest for public repositories. If the visibility changes, check the last one again: GitHub then applies the settings of the organization, which can turn it off.

```bash
# SECURITY.md needs this
gh api -X PUT repos/{owner}/{repo}/private-vulnerability-reporting
# Workflows of people from outside wait for approval
gh api -X PUT repos/{owner}/{repo}/actions/permissions/fork-pr-contributor-approval -f approval_policy=all_external_contributors
# Finds secrets, and refuses a push with one
gh api -X PATCH repos/{owner}/{repo} --input - <<< '{"security_and_analysis": {"secret_scanning": {"status": "enabled"}, "secret_scanning_push_protection": {"status": "enabled"}}}'
```

Then add who has to approve a release, under **Settings → Environments → release → Required reviewers**.

## Releases

A release publishes one of the two packages. **The same number means the same behavior in both languages.** Only the way pre-releases are written differs, because PyPI and npm want it so:

| | Python | TypeScript | Tags |
|---|---|---|---|
| Pre-release | `0.1.0a1` | `0.1.0-alpha.1` | `python-v0.1.0a1`, `js-v0.1.0-alpha.1` |
| Release | `0.1.0` | `0.1.0` | `python-v0.1.0`, `js-v0.1.0` |

If a change is only for one language, release only that package. The other one leaves that number out, so `0.1.0a4` can come right after `0.1.0a2`.

1. For Python, change the version in `python/pyproject.toml`, and run `uv lock` there. For TypeScript, run `npm version --no-git-tag-version 0.1.0-alpha.2` in `js/`.
2. Run `python3 scripts/models.py`, so that the integration tests use the newest models. If a new one causes trouble that can wait, put the old one back in `scripts/models.json` for this release.
3. Add what changed to [`CHANGELOG.md`](CHANGELOG.md). In `docs/`, run `npm run new-version 0.1` with the minor version, which [freezes the docs](docs/README.md#versions) for this release. Commit all of this, and merge.
4. Start [`release.yml`](.github/workflows/release.yml) with `publish`. It checks that CI has passed for that commit, runs the integration tests, and then publishes:

   ```bash
   gh workflow run release.yml -f package=python -f publish=true
   ```

5. Tag the commit, such as `python-v0.1.0a1`. The tag is only for people, and starts nothing. It can't be moved or deleted later.
6. Publish the docs: `gh workflow run docs.yml`.

Without `publish`, it only runs the integration tests. With it, **somebody has to approve** on the page of the run before anything is published. The top of `release.yml` says what has to be set up once.

### The first npm release

npm only lets a workflow publish a package that exists. So `0.1.0-alpha.0` goes out by hand, and `0.1.0-alpha.1` is the first one from the workflow, as in Python:

1. In `js/`, run `npm ci --ignore-scripts`, `npm test`, and `npm version --no-git-tag-version 0.1.0-alpha.0`. Then `npm publish --access public --tag latest`. Undo the change of the version with `git restore package.json package-lock.json`.
2. On npmjs.com, add a trusted publisher to the package: this repository, `release.yml`, and the environment `release`.
3. Release `0.1.0-alpha.1` with the workflow **within 2 days**. Otherwise the trusted publisher expires, and you have to add it again.
