import type { HumanMessage } from "@langchain/core/messages";
import type { RunnableConfig } from "@langchain/core/runnables";
import type { ReactAgent } from "langchain";
import { openInterrupts, Stop, stop } from "langgraph-stoppable";

// #region queue
/** One for each thread. */
export interface Queue {
  messages: HumanMessage[];
  runId?: string;
  paused: boolean;
}

/** Send everything in the queue, one message after the other. */
export async function sendAll(agent: ReactAgent, config: RunnableConfig, queue: Queue) {
  queue.paused = false;
  while (!queue.paused) {
    const message = queue.messages.shift();
    if (!message) return;
    queue.runId = message.id; // each message starts one run, so its id works for the run too
    const options = { ...config, control: new Stop({ runId: queue.runId }), streamMode: "messages" as const };
    const stream = await agent.stream({ messages: [message] }, options);
    for await (const [token] of stream) process.stdout.write(token.text);
    if ((await openInterrupts(agent, config)).length) return; // a tool waits for the user. Call this again after the decision
  }
}

/** Stop the reply, and send this message next. */
export async function sendNow(agent: ReactAgent, config: RunnableConfig, queue: Queue, message: HumanMessage) {
  queue.messages.unshift(message);
  await stop(agent, config, { runId: queue.runId });
}

/** Stop the reply, and send nothing else. The other messages stay in the queue. */
export async function stopAll(agent: ReactAgent, config: RunnableConfig, queue: Queue) {
  queue.paused = true;
  await stop(agent, config, { runId: queue.runId });
}
// #endregion queue
