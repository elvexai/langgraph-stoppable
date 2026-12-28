# langgraph-stoppable

Two packages that stop a LangGraph run at any moment, so that the next message works.

| | |
|---|---|
| `python/src/`, `python/tests/` | The Python package |
| `js/src/`, `js/test/` | The TypeScript package |
| `docs/content/` | The docs site, for users of both |
| `docs/versioned_docs/` | The docs of released versions. Don't change them with the code. `docs/README.md` says how they are made |
| `docs/examples/` | The code on the docs pages. The tests of both packages run it, so change it here and not in a page |
| `demo/` | The same agent, stopped with and without the package. The pictures in the readme and the docs are taken from it |
| `docs/design.md` | Why it's built this way. Read it before you change how stops, repairs or approvals work |

## Commands

```bash
# Python, in python/
uv run pytest -n 0 tests/test_stop.py       # one file. Without -n 0, it uses all processors
uv run pytest                               # everything that is free, in about a minute
uv run ruff check .. && uv run ruff format --check .. && uv run ty check

# TypeScript, in js/
npx vitest run stop                         # the files with "stop" in their name
npm test
npm run lint && npm run typecheck

# Docs, in docs/
npm run build                               # fails on broken links
```

**Never run the integration tests** (`-m integration`, `npm run test:integration`) unless somebody asks for it. They call real providers and cost money.

After a change to how stops, repairs or approvals work, also run the random conversations with `STOPPABLE_CONVERSATIONS=50`. `CONTRIBUTING.md` has the other settings, and how to release.

## What must stay true

- **A stop can come at any moment.** For new code, ask what happens when it comes before, during and right after it.
- **The conversation stays valid.** Every tool call has exactly one result, right after it. No reply is empty. Text that a person saw is saved.
- **Approvals.** A decision never reaches another interrupt. A tool that waits for approval never runs without it.
- **Nothing is swallowed.** Errors of the app, and a cancellation from outside, still reach the caller.
- **Nothing is shared between runs**, and no thread, task, listener or timer stays behind.
- **Python, sync and async, do the same.** Async functions start with `a`, like `areply`.
- **Both languages do the same.** If one can't, `docs/content/limitations.mdx` says why.
- **Texts that the model reads, marks and message ids don't change.** They are saved in people's databases, and a change breaks old conversations.

## Code and docs

- A fix comes with a test that fails without it.
- The title of a pull request starts with a type, preferably with the area, such as `fix(python): Keep the last word`. Never force-push `main`.
- Title types: `feature` = users of the packages can do something new, `improvement` = something the packages already do gets better, `fix` (or `bug`) = the packages did something wrong, `chore` = users notice nothing, such as tests, CI, tooling, docs and releases, also when it repairs something.
- Types are exact. No `Any` in public signatures where a real type exists, and no `any` in TypeScript.
- Users need the docs and `CHANGELOG.md` to match what they see, so change them together with the code.
- Write docs in short, plain sentences for somebody who reads about this for the first time. Say which functions in an example are the reader's own.
