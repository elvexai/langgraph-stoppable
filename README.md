# langgraph-stoppable

Stop a LangGraph run at any moment, even while the model is writing or a tool is working. What was done so far is kept, the model knows what was cut off, and you can send the next message as soon as the stream has ended.

There are two packages, for Python and for TypeScript:

```bash
pip install langgraph-stoppable
npm install langgraph-stoppable@next
```

In Python, it looks like this. The [TypeScript package](https://github.com/elvexai/langgraph-stoppable/blob/main/js/README.md) has the same functions.

```python
import uuid

from langchain.agents import create_agent
from langgraph_stoppable import Stop, astop
from langgraph_stoppable.middleware import StoppableMiddleware

agent = create_agent(
    model, tools, middleware=[..., StoppableMiddleware(saver)], checkpointer=saver
)  # last in the list!

run_id = str(uuid.uuid4())
async for part in agent.astream(input, config, control=Stop(run_id=run_id)):  # a new one for each run
    ...

# Meanwhile, in another request. It can be on another server, and come before the run has begun. The stream ends by itself
await astop(agent, config, run_id=run_id)
```

- **Put `StoppableMiddleware` last in the list of middleware.** Otherwise, middleware that removes personal data never sees the text that
  was cut off, and [more](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/content/guides/agents.mdx#put-it-last).
- The text people saw stays in the conversation. Finished tools keep their results, and the model is told about the others.
- It works with `create_agent`, deepagents and [custom graphs](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/content/guides/custom-graphs.mdx).
- [`resume()`](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/content/guides/human-in-the-loop.mdx) makes sure that a yes goes to the interrupt it was meant for.
- A stop goes through your checkpointer, so it [works on more than one server](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/content/guides/persistence.mdx) without Redis.
- It works in sync and async graphs, and [has limitations](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/content/limitations.mdx).

To begin, read [Getting started](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/content/getting-started.mdx). It has a whole program to copy and run. All docs are in [`docs/`](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/content/index.mdx). [The design](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/design.md) explains why it's built this way.

## Developing

[`CONTRIBUTING.md`](https://github.com/elvexai/langgraph-stoppable/blob/main/CONTRIBUTING.md) says how to run the tests, and what CI and a release do.

## License

[MIT](https://github.com/elvexai/langgraph-stoppable/blob/main/LICENSE)
