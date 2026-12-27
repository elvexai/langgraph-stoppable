# langgraph-stoppable

Stop a LangGraph run at any moment, even while the model is writing or a tool is working. What was done so far is kept, the model knows what was cut off, and you can send the next message as soon as the stream has ended.

There are two packages with the same functions. Each README has a short example:

| | |
|---|---|
| [Python](python/README.md) | `pip install langgraph-stoppable` |
| [TypeScript](js/README.md) | `npm install langgraph-stoppable` |

## Why not just cancel the run?

Because the next message then goes wrong. Here is the same agent with and without this package.

**You stop it while it writes.** The text you saw stays, and the agent knows what it said:

![After the user stops a reply, plain LangGraph has lost the text and the agent asks what Saturday was. With langgraph-stoppable, the text is saved and the agent changes only Sunday.](docs/static/examples/writing.png)

**You stop it while tools work.** Finished tools keep their results, and the agent knows which ones were cut off:

![After the user stops two emails, plain LangGraph has lost both results and gets no reply. With langgraph-stoppable, the agent knows that one was sent and that the other may have been.](docs/static/examples/tools.png)

**You write something instead of approving a tool.** The conversation goes on:

![The user writes something else instead of approving a booking. Plain LangGraph gets no reply. With langgraph-stoppable, the agent asks to approve the new booking.](docs/static/examples/approval.png)

These are pictures of [the demo](demo/README.md), with a fake model and scripted replies. You can run it without an API key.

## What you get

- The text people saw stays in the conversation. Finished tools keep their results, and the model is told about the others.
- It works with LangChain agents, deepagents and [custom graphs](https://elvexai.github.io/langgraph-stoppable/guides/custom-graphs).
- [Approvals](https://elvexai.github.io/langgraph-stoppable/guides/human-in-the-loop) go to the interrupt they were meant for, also after a stop.
- A stop goes through your checkpointer, so it [works on more than one server](https://elvexai.github.io/langgraph-stoppable/guides/persistence) without Redis.
- It [has limitations](https://elvexai.github.io/langgraph-stoppable/limitations).

To begin, read [Getting started](https://elvexai.github.io/langgraph-stoppable/getting-started). It has a whole program to copy and run. [The docs](https://elvexai.github.io/langgraph-stoppable/) have everything else. [The design](docs/design.md) explains why it's built this way.

## Developing

[`CONTRIBUTING.md`](CONTRIBUTING.md) says how to run the tests, and what CI and a release do.

## License

[MIT](LICENSE)
