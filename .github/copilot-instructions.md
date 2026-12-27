# Reviewing this repository

Read [`AGENTS.md`](../AGENTS.md) first. Its section "What must stay true" is what a review should check. The most important ones:

- What happens when a stop comes before, during and right after the new code?
- Does every tool call still have exactly one result, right after it?
- Can a decision reach the wrong interrupt, or a tool run without its approval?
- Does the other language, and the sync or async version, behave the same?
- Does a fix come with a test that fails without it?

`docs/content/limitations.mdx` has the known limitations. Ruff, ty, tsc and Biome run in CI, so don't comment on style that they accept. Never run the integration tests, because they cost money.
