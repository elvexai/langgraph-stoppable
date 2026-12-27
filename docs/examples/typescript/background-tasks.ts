import { AsyncLocalStorage } from "node:async_hooks";
import { setTimeout as sleep } from "node:timers/promises";
import { HumanMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import { type ReactAgent, type ToolRuntime, tool } from "langchain";
import { openInterrupts, Stop } from "langgraph-stoppable";
import { z } from "zod";
import { type Queue, sendAll } from "./queueing.js";

type ExportOrders = (year: number, signal?: AbortSignal) => Promise<string>;

export function forOneReply(exportOrders: ExportOrders, deleteFile: (year: number) => Promise<void>) {
  // #region reply
  /** The jobs of the reply that each thread is working on. */
  const replies = new Map<string, { end: AbortController; jobs: Map<number, Promise<string>> }>();

  async function runExport(year: number, signal: AbortSignal) {
    try {
      return await exportOrders(year, signal);
    } catch (error) {
      if (signal.aborted) await deleteFile(year); // clean up what is half done
      throw error;
    }
  }

  const startExport = tool(
    async ({ year }, runtime: ToolRuntime) => {
      const { end, jobs } = replies.get(runtime.configurable?.thread_id)!;
      const job = runExport(year, end.signal);
      job.catch(() => {}); // get_export throws the error
      jobs.set(year, job);
      return "Started.";
    },
    {
      name: "start_export",
      description:
        "Start an export of a year's orders. Do other work meanwhile, and call get_export before you answer.",
      schema: z.object({ year: z.number() }),
    },
  );

  const getExport = tool(
    async ({ year }, runtime: ToolRuntime) =>
      replies.get(runtime.configurable?.thread_id)?.jobs.get(year) ?? "You haven't started this export.",
    {
      name: "get_export",
      description: "Wait for an export that you started, and get the name of its file.",
      schema: z.object({ year: z.number() }),
    },
  );

  async function send(agent: ReactAgent, threadId: string, runId: string, text: string) {
    const end = new AbortController();
    const jobs = new Map<number, Promise<string>>();
    replies.set(threadId, { end, jobs });
    const config = { configurable: { thread_id: threadId }, control: new Stop({ runId }) };
    try {
      const input = { messages: [{ role: "user", content: text }] };
      const stream = await agent.stream(input, { ...config, streamMode: "messages" as const });
      for await (const [token] of stream) process.stdout.write(token.text);
    } finally {
      end.abort(); // does nothing to jobs that are done
      const cleanedUp = Promise.allSettled(jobs.values());
      await Promise.race([cleanedUp, sleep(5000, undefined, { ref: false })]);
      replies.delete(threadId);
    }
  }
  // #endregion reply
  return { tools: [startExport, getExport], send };
}

export function forLater(exportOrders: ExportOrders, build: (tools: StructuredToolInterface[]) => ReactAgent) {
  // #region later
  const queues = new Map<string, Queue>(); // for each thread
  const loops = new Map<string, Promise<void>>();
  const outside = AsyncLocalStorage.snapshot(); // what runs in this isn't part of a run

  function queueOf(threadId: string): Queue {
    const queue = queues.get(threadId) ?? { messages: [], paused: false };
    queues.set(threadId, queue);
    return queue;
  }

  /** Send what's in the queue. Also call this after you add a message of the user. */
  function startLoop(threadId: string) {
    if (loops.has(threadId)) return;
    const loop = sendAll(agent, { configurable: { thread_id: threadId } }, queueOf(threadId));
    const ended = loop.catch(console.error).finally(() => loops.delete(threadId));
    loops.set(threadId, ended);
  }

  async function runExport(threadId: string, year: number) {
    const result = await exportOrders(year).then(
      (file) => `is done: ${file}`,
      (error: Error) => `failed: ${error.name}`,
    );
    const queue = queueOf(threadId);
    const content = `<job>The export of ${year} ${result}</job>`;
    queue.messages.push(new HumanMessage({ content, id: crypto.randomUUID() }));
    const waiting = await openInterrupts(agent, { configurable: { thread_id: threadId } });
    if (!waiting.length && !queue.paused) startLoop(threadId);
  }

  const startExport = tool(
    async ({ year }, runtime: ToolRuntime) => {
      outside(() => void runExport(runtime.configurable?.thread_id, year).catch(console.error));
      return "Started.";
    },
    {
      name: "start_export",
      description: "Start an export of a year's orders. A <job> message tells you when it ends, so don't wait for it.",
      schema: z.object({ year: z.number() }),
    },
  );
  // #endregion later
  const agent = build([startExport]);
  return { agent, queueOf, startLoop };
}
