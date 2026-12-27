# langgraph-stoppable

Stop a LangGraph run at any moment, even while the model is writing or a tool is working. What was done so far is kept, the model knows what was cut off, and you can send the next message as soon as the stream has ended.

There are two packages with the same functions. Each README has a short example:

| | |
|---|---|
| [Python](python/README.md) | `pip install langgraph-stoppable` |
| [TypeScript](js/README.md) | `npm install langgraph-stoppable@next` |

- The text people saw stays in the conversation. Finished tools keep their results, and the model is told about the others.
- It works with LangChain agents, deepagents and [custom graphs](docs/content/guides/custom-graphs.mdx).
- [Approvals](docs/content/guides/human-in-the-loop.mdx) go to the interrupt they were meant for, also after a stop.
- A stop goes through your checkpointer, so it [works on more than one server](docs/content/guides/persistence.mdx) without Redis.
- It [has limitations](docs/content/limitations.mdx).

To begin, read [Getting started](docs/content/getting-started.mdx). It has a whole program to copy and run. All docs are in [`docs/`](docs/content/index.mdx). [The design](docs/design.md) explains why it's built this way.

## Developing

[`CONTRIBUTING.md`](CONTRIBUTING.md) says how to run the tests, and what CI and a release do.

## License

[MIT](LICENSE)
