# langgraph-stoppable

Stop a LangGraph run at any moment, even while the model is writing or a tool is working. What was done so far is kept, the model knows what was cut off, and you can send the next message as soon as the stream has ended.

There are two packages with the same functions. Each README has a short example:

| | |
|---|---|
| [Python](python/README.md) | `pip install langgraph-stoppable` |
| [TypeScript](js/README.md) | `npm install langgraph-stoppable` |

## Why not just cancel the run?

Because the next message then goes wrong. LangGraph's own `RunControl` doesn't help either: it's made for shutting down servers, and only stops between two steps.

| | Stops right away | Keeps what was done | The next message works |
|---|---|---|---|
| Cancel the run | ✓ | ✗ | Only if no tool was working |
| LangGraph's `RunControl` | ✗ Waits for the model and the tools | ✓ | Only if no tool was about to start |
| **langgraph-stoppable** | **✓** | **✓** | **✓** |

Here is the same agent, stopped in all three ways.

**You stop it while it writes.** The text you saw stays, and the agent knows what it said:

![After the user stops a reply, cancelling has lost the text, and the agent asks what Saturday was. RunControl lets the model write to the end. With langgraph-stoppable, the text up to the stop is saved, and the agent changes only Sunday.](docs/static/examples/writing.png)

**You stop it while tools work.** Booking a flight takes a while, and nobody wants to pay twice. Finished tools keep their results, and the agent knows which ones were cut off:

![The user stops while the agent books two flights. Cancelling has lost both results, and the user gets no reply. With RunControl, the second flight is booked anyway. With langgraph-stoppable, the agent knows that one is booked and that the other may be.](docs/static/examples/tools.png)

**You write something instead of approving a tool.** The conversation goes on:

![The user writes something else instead of approving a booking. Plain LangGraph gets no reply. With langgraph-stoppable, the agent asks to approve the new booking.](docs/static/examples/approval.png)

These are pictures of [the demo](demo/README.md), with a fake model and scripted replies. You can run it without an API key.

## What you get

- The text people saw stays in the conversation. Finished tools keep their results, and the model is told about the others.
- It [repairs threads](https://elvexai.github.io/langgraph-stoppable/guides/repair) that no longer work because a tool call has no result.
- It works with LangChain agents, deepagents and [custom graphs](https://elvexai.github.io/langgraph-stoppable/guides/custom-graphs).
- [Approvals](https://elvexai.github.io/langgraph-stoppable/guides/human-in-the-loop) go to the interrupt they were meant for, also after a stop.
- A stop goes through your checkpointer, so it [works on more than one server](https://elvexai.github.io/langgraph-stoppable/guides/persistence) without Redis.
- It [has limitations](https://elvexai.github.io/langgraph-stoppable/limitations).

To begin, read [Getting started](https://elvexai.github.io/langgraph-stoppable/getting-started). It has a whole program to copy and run. [The docs](https://elvexai.github.io/langgraph-stoppable/) have everything else. [The design](docs/design.md) explains why it's built this way.

## Developing

[`CONTRIBUTING.md`](CONTRIBUTING.md) says how to run the tests, and what CI and a release do.

## License

[MIT](LICENSE)
