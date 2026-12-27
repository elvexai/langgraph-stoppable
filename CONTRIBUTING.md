# Contributing

You need [uv](https://docs.astral.sh/uv/) for Python, and the current LTS of Node.js for TypeScript and the docs.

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
| `STOPPABLE_CONVERSATIONS=50` | How many conversations each random test plays. The default is 5. CI plays 8 for a pull request and 50 for a release. Use 50 or more after you change how stops, repairs or approvals work |
| `STOPPABLE_SEED=7` | Other conversations |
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
about $0.60 for each language. So they never run by themselves, also when you have keys in your shell. CI runs them only for a release.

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

## Pull requests

- **A fix comes with a test** that fails without it.
- **Both languages behave the same.** If one can't, [`limitations.mdx`](docs/content/limitations.mdx) says why.
- **Texts that the model reads, marks and message ids stay as they are.** They are saved in people's databases, so a change breaks old conversations.
- **[`CHANGELOG.md`](CHANGELOG.md) has a line** for what users notice.

[`docs/design.md`](docs/design.md) explains why the packages are built the way they are.

[`ci.yml`](.github/workflows/ci.yml) runs everything that is free, also for forks. The check `ok` has to pass.

Copilot doesn't review by itself, because each review costs money, also in public repositories. To get one, add Copilot as a reviewer. GitHub
estimates $0.25 for a "Lite" review and $1.50 for a "Balanced" one, and whoever asks needs a paid Copilot plan.
[`copilot-instructions.md`](.github/copilot-instructions.md) says what it looks for, and
[`copilot-setup-steps.yml`](.github/workflows/copilot-setup-steps.yml) installs what it needs to run the tests.

### Set up once

For somebody with admin rights, after the first push:

```bash
gh api repos/{owner}/{repo}/rulesets --input .github/rulesets/main.json
```

This makes pull requests and the check `ok` required on `main`.

On the day the repository becomes public, also turn on private reports of vulnerabilities, which [`SECURITY.md`](SECURITY.md) needs:

```bash
gh api -X PUT repos/{owner}/{repo}/private-vulnerability-reporting
```

## Releases

Each package has its own version, and a release publishes one of them.

1. For Python, change the version in `python/pyproject.toml`, and run `uv lock` there. For TypeScript, run `npm version --no-git-tag-version 0.1.0-alpha.2` in `js/`.
2. Add what changed to [`CHANGELOG.md`](CHANGELOG.md), and merge.
3. Start [`release.yml`](.github/workflows/release.yml) with `publish`. It runs the free tests and the integration tests, and then publishes:

   ```bash
   gh workflow run release.yml -f package=python -f publish=true
   ```

4. Tag the commit as `python-v0.1.0a1` or `js-v0.1.0-alpha.1`. The tag is only for people, and starts nothing.

Without `publish`, it only runs the tests. **Nobody has to approve a release while the repository is private**, because GitHub's Team plan only offers that for public ones. The top of `release.yml` says what has to be set up once.

### The first npm release

npm only lets a workflow publish a package that exists. So the first version goes out by hand:

1. In `js/`, run `npm ci --ignore-scripts`, `npm test`, and `npm publish --access public --tag next`. This publishes `0.1.0-alpha.1`.
2. On npmjs.com, add a trusted publisher to the package: this repository, `release.yml`, and the environment `release`.
3. Release `0.1.0-alpha.2` with the workflow **within 2 days**. Otherwise the trusted publisher expires, and you have to add it again.
