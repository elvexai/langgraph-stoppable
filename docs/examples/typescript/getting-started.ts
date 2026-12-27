// #region all
import { MemorySaver } from "@langchain/langgraph";
import { createAgent } from "langchain";
import { Stop, stop } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";

const checkpointer = new MemorySaver(); // In production, use a persistent checkpointer, such as Postgres.

const agent = createAgent({
  model: "anthropic:claude-haiku-5-5", // Needs @langchain/anthropic and ANTHROPIC_API_KEY. Any other model works too.
  middleware: [
    // Your other middleware goes here.
    stoppableMiddleware({ checkpointer }), // Always last.
  ],
  checkpointer, // The same one that stoppableMiddleware gets.
});

const config = { configurable: { thread_id: "1" } };

async function send(text: string, runId: string) {
  // Keep the options in a variable: LangChain's types don't list `control` yet.
  const options = {
    ...config,
    control: new Stop({ runId }), // This is what makes the run stoppable. Make a new one for each run.
    streamMode: "messages" as const,
  };
  const stream = await agent.stream({ messages: [{ role: "user", content: text }] }, options);
  for await (const [token] of stream) process.stdout.write(token.text);
}

const runId = crypto.randomUUID(); // In a web app, the page makes this up, so that it can stop the run right away.

// With a checkpointer that all servers share, you can call this on any of them, even before the run has begun.
setTimeout(() => stop(agent, config, { runId }), 2000);
await send("Tell me a long story about a lighthouse.", runId);

// The stream has ended by itself. Always wait for that before you send the next message.
console.log("\n\n--- next message ---\n");
await send("What was the last thing you told me?", crypto.randomUUID());
// #endregion all
