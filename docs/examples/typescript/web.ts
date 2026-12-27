import { AIMessageChunk } from "@langchain/core/messages";
import type { ReactAgent } from "langchain";
import { Stop, stop } from "langgraph-stoppable";

// #region web
/** POST /threads/:threadId/messages. The page makes up `runId`, a new one for each message. */
export async function send(agent: ReactAgent, threadId: string, request: Request): Promise<Response> {
  const { runId, text } = (await request.json()) as { runId: string; text: string };
  const options = {
    configurable: { thread_id: threadId },
    control: new Stop({ runId }),
    streamMode: "messages" as const,
  };
  let open = true;
  const reply = new ReadableStream<string>({
    async start(controller) {
      try {
        const stream = await agent.stream({ messages: [{ role: "user", content: text }] }, options);
        for await (const [token] of stream) {
          if (open && AIMessageChunk.isInstance(token)) controller.enqueue(token.text); // only what the model writes
        }
        if (open) controller.close();
      } catch (error) {
        if (!open) throw error;
        controller.error(error);
      }
    },
    cancel() {
      open = false; // the page was closed. The run goes on
    },
  });
  return new Response(reply.pipeThrough(new TextEncoderStream()));
}

/** POST /threads/:threadId/runs/:runId/stop */
export async function stopRun(agent: ReactAgent, threadId: string, runId: string): Promise<Response> {
  await stop(agent, { configurable: { thread_id: threadId } }, { runId });
  return new Response();
}
// #endregion web
