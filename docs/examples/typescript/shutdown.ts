import type { RunnableConfig } from "@langchain/core/runnables";
import { isGraphDrained } from "@langchain/langgraph";
import type { ReactAgent } from "langchain";
import { Stop } from "langgraph-stoppable";

// #region shutdown
type Input = Parameters<ReactAgent["stream"]>[0];

/** The runs on this server. */
export const running = new Set<Stop>();

export async function run(
  agent: ReactAgent,
  config: RunnableConfig,
  message: Input,
  runId: string,
  continueLater: (config: RunnableConfig) => Promise<void>, // yours. It could add a job to a queue, for example
) {
  const control = new Stop({ runId });
  running.add(control);
  try {
    const options = { ...config, control, streamMode: "messages" as const };
    for await (const _ of await agent.stream(message, options)) {
      // show it on the page
    }
  } catch (error) {
    if (!isGraphDrained(error)) throw error;
    await continueLater(config); // on another server
  } finally {
    running.delete(control);
  }
}

/** Call this when the server is told to end, usually by the signal SIGTERM. Then wait until `running` is empty. */
export function shutDown() {
  for (const control of running) control.requestDrain();
}
// #endregion shutdown
