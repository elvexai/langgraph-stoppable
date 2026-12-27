import { type AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import { MemorySaver, type StateSnapshot } from "@langchain/langgraph";
import { type AgentMiddleware, createAgent } from "langchain";
import { Stop } from "langgraph-stoppable";
import { type StoppableOptions, stoppableMiddleware } from "langgraph-stoppable/middleware";
import { Scripted, type Turn } from "./fakes.js";

export const CONFIG = { configurable: { thread_id: "1" } };
export const SLOW = "one two three four five six seven eight";

export const say = (text = "hi") => ({ messages: [new HumanMessage(text)] });

/** An agent or a graph. */
export interface Runs {
  invoke(input: unknown, config?: object): Promise<unknown>;
  stream(input: unknown, config?: object): Promise<AsyncIterable<unknown>>;
  getState(config: object, options?: object): Promise<StateSnapshot>;
  checkpointer?: never;
}

export async function messagesOf(graph: Pick<Runs, "getState">): Promise<BaseMessage[]> {
  return (await graph.getState(CONFIG)).values.messages;
}

export function agent(
  turns: Turn[],
  tools: StructuredToolInterface[] = [],
  { before = [], ...options }: StoppableOptions & { before?: AgentMiddleware[] } = {},
) {
  const checkpointer = new MemorySaver();
  const model = new Scripted({ turns, delay: 2 });
  const middleware = [...before, stoppableMiddleware({ checkpointer, ...options })];
  return { model, checkpointer, graph: createAgent({ model, tools, middleware, checkpointer }) as unknown as Runs };
}

/** Runs the graph, and stops it once `seen` is true for a streamed message. */
export async function stopWhen(graph: Pick<Runs, "stream">, seen: (message: AIMessage) => boolean, stop = new Stop()) {
  for await (const part of await graph.stream(say(), { ...CONFIG, control: stop, streamMode: "messages" })) {
    if (!stop.stopped && seen((part as [AIMessage])[0])) stop.stop();
  }
  return stop;
}

export async function until(condition: () => boolean, ms = 3000): Promise<void> {
  const end = Date.now() + ms;
  while (!condition()) {
    if (Date.now() > end) throw new Error("it never happened");
    await new Promise((resolve) => setTimeout(resolve, 1));
  }
}
