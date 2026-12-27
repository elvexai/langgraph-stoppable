# langgraph-stoppable

Stop a LangGraph.js run at any moment, even while the model is writing or a tool is working. What was done so far is kept, the model knows what was cut off, and you can send the next message as soon as the stream has ended.

```bash
npm install langgraph-stoppable
```

There are only pre-releases so far. The package is ESM only, and needs Node 20.3 or newer.

```ts
import { createAgent } from "langchain";
import { Stop, stop } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";

const agent = createAgent({ model, tools, checkpointer, middleware: [stoppableMiddleware({ checkpointer })] }); // last in the list!

const config = { configurable: { thread_id: "1" } };
const runId = crypto.randomUUID();
const options = { ...config, control: new Stop({ runId }), streamMode: "messages" as const }; // a new Stop for each run
for await (const [token] of await agent.stream({ messages }, options)) show(token.text);

// Meanwhile, in another request. It can be on another server, and come before the run has begun. The stream ends by itself
await stop(agent, config, { runId });
```

To begin, read [Getting started](https://elvexai.github.io/langgraph-stoppable/getting-started). It has a whole program to copy and run.

## Development

[`CONTRIBUTING.md`](https://github.com/elvexai/langgraph-stoppable/blob/main/CONTRIBUTING.md) says how to run the tests.

## License

[MIT](LICENSE)
