import type { ReactAgent } from "langchain";
import { Stop, stop } from "langgraph-stoppable";

// #region chat
/** Send a message, and stream the reply. `runId` is a new one for each message, such as a UUID. */
export async function* send(agent: ReactAgent, threadId: string, runId: string, text: string) {
  const options = {
    configurable: { thread_id: threadId },
    control: new Stop({ runId }),
    streamMode: "messages" as const,
  };
  const stream = await agent.stream({ messages: [{ role: "user", content: text }] }, options);
  for await (const [token] of stream) yield token.text;
}

/** Call this from anywhere that has the same checkpointer. */
export async function stopRun(agent: ReactAgent, threadId: string, runId: string): Promise<boolean> {
  return stop(agent, { configurable: { thread_id: threadId } }, { runId });
}
// #endregion chat
