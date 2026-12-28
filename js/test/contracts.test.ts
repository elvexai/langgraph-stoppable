/** What this package needs from LangGraph.js and LangChain.js. If one of these fails after an upgrade, look here first. */

import { tool } from "@langchain/core/tools";
import {
  getConfig,
  interrupt,
  type LangGraphRunnableConfig,
  MemorySaver,
  MessagesAnnotation,
  type RunControl,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { createAgent, createMiddleware } from "langchain";
import { currentStop, Stop, stopped } from "langgraph-stoppable";
import { expect, test } from "vitest";
import { z } from "zod";
import { interruptId } from "../src/messages.js";
import { ai, Scripted, tc } from "./fakes.js";
import { CONFIG, say } from "./helpers.js";

const empty = { messages: [] };

test("nodes, subgraphs and tools get the same object", async () => {
  const seen: [string, RunControl | undefined][] = [];
  const look = tool(
    async (_, config: LangGraphRunnableConfig) => {
      seen.push(["tool", config.control]);
      return "";
    },
    { name: "look", schema: z.object({}) },
  );
  const node = async (_: unknown, config: LangGraphRunnableConfig) => {
    seen.push(["getConfig", getConfig()?.control], ["argument", config.control]);
    await look.invoke({}, config);
    return {};
  };
  const inner = new StateGraph(MessagesAnnotation).addNode("node", node).addEdge(START, "node").compile();
  const callsIt = async () => {
    await inner.invoke(empty);
    return {};
  };
  const graph = new StateGraph(MessagesAnnotation)
    .addNode("node", node)
    .addNode("inner", inner)
    .addNode("calls", callsIt)
    .addEdge(START, "node")
    .addEdge("node", "inner")
    .addEdge("inner", "calls")
    .compile();
  const control = new Stop();
  const ways = {
    invoke: () => graph.invoke(empty, { control }),
    stream: async () => {
      for await (const _ of await graph.stream(empty, { control }));
    },
    streamEvents: async () => {
      for await (const _ of graph.streamEvents(empty, { version: "v2", control }));
    },
  };
  for (const [name, run] of Object.entries(ways)) {
    seen.length = 0;
    await run();
    expect(seen, name).toHaveLength(9);
    for (const [where, got] of seen) expect(got, `${name}, ${where}`).toBe(control);
  }
});

test("every hook of a middleware gets the same object", async () => {
  const seen: Record<string, unknown> = {};
  const look = (name: string) => {
    seen[name] = getConfig()?.control;
    return undefined;
  };
  const spy = createMiddleware({
    name: "Spy",
    beforeAgent: () => look("beforeAgent"),
    beforeModel: () => look("beforeModel"),
    afterModel: () => look("afterModel"),
    afterAgent: () => look("afterAgent"),
    wrapModelCall: (request, handler) => {
      look("wrapModelCall");
      return handler(request);
    },
    wrapToolCall: (request, handler) => {
      look("wrapToolCall");
      return handler(request);
    },
  });
  const quick = tool(async () => "x", { name: "quick", schema: z.object({}) });
  const model = new Scripted({ turns: [ai("", tc("quick")), ai("done")] });
  const control = new Stop();
  await createAgent({ model, tools: [quick], middleware: [spy] }).invoke(say(), { control } as object);
  expect(Object.keys(seen)).toHaveLength(6);
  for (const [hook, got] of Object.entries(seen)) expect(got, hook).toBe(control);
});

test("in a tool, getConfig() has the signal but not `control`", async () => {
  // If this fails, `currentStop` may not need `levels` any more.
  let inside: LangGraphRunnableConfig | undefined;
  const look = tool(
    async () => {
      inside = getConfig();
      return "";
    },
    { name: "look", schema: z.object({}) },
  );
  const node = async (_: unknown, config: LangGraphRunnableConfig) => {
    await look.invoke({}, config);
    return {};
  };
  const graph = new StateGraph(MessagesAnnotation).addNode("node", node).addEdge(START, "node").compile();
  const { signal } = new AbortController();
  await graph.invoke(empty, { control: new Stop(), signal });
  expect(inside?.control).toBeUndefined();
  expect(inside?.signal).toBeDefined();
});

test("draining still works", async () => {
  const ran: string[] = [];
  const graph = new StateGraph(MessagesAnnotation)
    .addNode("one", async () => {
      ran.push("one");
      currentStop()?.requestDrain();
      return {};
    })
    .addNode("two", async () => {
      ran.push("two");
      return {};
    })
    .addEdge(START, "one")
    .addEdge("one", "two")
    .compile({ checkpointer: new MemorySaver() });
  await graph.invoke(empty, { ...CONFIG, control: new Stop() }).catch((error) => expect(error.name).toMatch(/Drain/));
  expect(ran).toEqual(["one"]);
  await graph.invoke(null, { ...CONFIG, control: new Stop() });
  expect(ran).toEqual(["one", "two"]);
});

test("stopped() is false without a stop", async () => {
  const seen: boolean[] = [];
  const node = async () => {
    seen.push(stopped());
    return {};
  };
  await new StateGraph(MessagesAnnotation).addNode("n", node).addEdge(START, "n").compile().invoke(empty);
  expect(seen).toEqual([false]);
});

test("LangGraph ignores saved writes of tasks that it doesn't know", async () => {
  const checkpointer = new MemorySaver();
  const graph = new StateGraph(MessagesAnnotation)
    .addNode("asks", async () => ({ messages: [{ role: "ai", content: interrupt("?") as string }] }))
    .addEdge(START, "asks")
    .compile({ checkpointer });
  await graph.invoke(empty, CONFIG);
  const before = await graph.getState(CONFIG);
  await checkpointer.putWrites(before.config, [["__stoppable_resume__", { x: "y" }]], "nobody");
  expect(await graph.getState(CONFIG)).toEqual(before);
});

test("the id of an interrupt says which task it belongs to", async () => {
  const checkpointer = new MemorySaver();
  const inner = new StateGraph(MessagesAnnotation)
    .addNode("asks", () => interrupt("?") as typeof empty)
    .addEdge(START, "asks")
    .compile();
  const graph = new StateGraph(MessagesAnnotation)
    .addNode("asks", () => interrupt("?") as typeof empty)
    .addNode("calls", async () => inner.invoke(empty))
    .addEdge(START, "asks")
    .addEdge(START, "calls")
    .compile({ checkpointer });
  await graph.invoke(empty, CONFIG);
  const { tasks } = await graph.getState(CONFIG);
  const own = tasks.map((task) => [task.name, task.interrupts[0]?.id === interruptId(`${task.name}:${task.id}`)]);
  expect(Object.fromEntries(own)).toEqual({ asks: true, calls: false });
  const saved = await checkpointer.getTuple(CONFIG);
  expect(saved?.pendingWrites?.filter(([, channel]) => channel === "__interrupt__")).toHaveLength(2);
  expect(Object.keys(saved?.checkpoint.channel_versions ?? {})).toEqual(
    expect.arrayContaining(["branch:to:asks", "branch:to:calls"]),
  );
});
