# langgraph-stoppable

Stop a LangGraph run at any moment, even while the model is writing or a tool is working. What was done so far is kept, the model knows what was cut off, and you can send the next message as soon as the stream has ended.

```bash
pip install langgraph-stoppable
```

It needs Python 3.11 or newer. There are only pre-releases so far.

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
  was cut off, and [more](https://elvexai.github.io/langgraph-stoppable/guides/agents#put-it-last).
- The text people saw stays in the conversation. Finished tools keep their results, and the model is told about the others.
- It works with `create_agent`, deepagents and [custom graphs](https://elvexai.github.io/langgraph-stoppable/guides/custom-graphs).
- [`resume()`](https://elvexai.github.io/langgraph-stoppable/guides/human-in-the-loop) makes sure that a yes goes to the interrupt it was meant for.
- A stop goes through your checkpointer, so it [works on more than one server](https://elvexai.github.io/langgraph-stoppable/guides/persistence) without Redis.
- It works in sync and async graphs, and [has limitations](https://elvexai.github.io/langgraph-stoppable/limitations).

To begin, read [Getting started](https://elvexai.github.io/langgraph-stoppable/getting-started). It has a whole program to copy and run. [The docs](https://elvexai.github.io/langgraph-stoppable/) have everything else. [The design](https://github.com/elvexai/langgraph-stoppable/blob/main/docs/design.md) explains why it's built this way.

## Development

[`CONTRIBUTING.md`](https://github.com/elvexai/langgraph-stoppable/blob/main/CONTRIBUTING.md) says how to run the tests.

## License

[MIT](https://github.com/elvexai/langgraph-stoppable/blob/main/LICENSE)
