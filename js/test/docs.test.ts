/** Runs the examples in the docs. */

import { AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { InMemoryStore, MemorySaver, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { createAgent, humanInTheLoopMiddleware, type ReactAgent, tool } from "langchain";
import { currentStop, markOf, openInterrupts, resume, Stop, stop } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { beforeEach, describe, expect, test, vi } from "vitest";
import { z } from "zod";
import * as agent from "./examples/agent.js";
import * as approvals from "./examples/approvals.js";
import * as background from "./examples/background-tasks.js";
import * as customGraph from "./examples/custom-graph.js";
import { invoiceTool } from "./examples/emails.js";
import * as queueing from "./examples/queueing.js";
import * as repair from "./examples/repair.js";
import * as shutdown from "./examples/shutdown.js";
import * as subagents from "./examples/subagents.js";
import * as tokens from "./examples/tokens.js";
import * as web from "./examples/web.js";
import { ai, problem, Scripted, type Turn, tc } from "./fakes.js";
import { CONFIG, messagesOf, type Runs, SLOW, say, until } from "./helpers.js";

const answers: string[] = []; // what the user types
vi.mock("node:readline/promises", () => ({
  createInterface: () => ({ question: async () => answers.shift(), close: () => {} }),
}));

type Three = [HumanMessage, HumanMessage, HumanMessage];
const NOTE = "[The user stopped you here.]";
const read = (graph: unknown) => messagesOf(graph as Runs);

const buildAgent = (model: Scripted, tools: StructuredToolInterface[], checkpointer: MemorySaver) =>
  createAgent({ model, tools, middleware: [stoppableMiddleware({ checkpointer })], checkpointer });

test("getting started", async () => {
  const story = ai(Array.from({ length: 2000 }, (_, i) => `word${i}`).join(" "));
  const model = new Scripted({ turns: [story, ai("It was word something.")], delay: 5 });
  vi.doMock("langchain", async (original) => {
    const langchain = await original<typeof import("langchain")>();
    return { ...langchain, createAgent: (options: object) => langchain.createAgent({ ...options, model }) };
  });
  let out = "";
  const print = (text: unknown) => {
    out += text;
    return true;
  };
  const write = vi.spyOn(process.stdout, "write").mockImplementation(print);
  const log = vi.spyOn(console, "log").mockImplementation(print);
  const wait = globalThis.setTimeout;
  const sooner = vi // the example waits 2 seconds
    .spyOn(globalThis, "setTimeout")
    .mockImplementation(((done: () => void, ms?: number) => wait(done, Math.min(ms ?? 0, 500))) as never);
  try {
    await import("./examples/getting-started.js");
  } finally {
    for (const mock of [write, log, sooner]) mock.mockRestore();
    vi.doUnmock("langchain");
  }
  const [first, second] = out.split("--- next message ---");
  expect(first).toContain("word20 ");
  expect(first).not.toContain("word1999");
  expect(second).toContain("word something");
  expect(model.seen[1]?.[1]?.text).toContain("word20 "); // the model knows what it had said
});

test("agent", async () => {
  const story = ai(Array.from({ length: 2000 }, (_, i) => `word${i}`).join(" "));
  const graph = buildAgent(new Scripted({ turns: [story, ai("fine")], delay: 5 }), [], new MemorySaver());
  let seen = "";
  for await (const text of agent.send(graph, "1", "a", "hi")) {
    seen += text;
    if (text.startsWith("word20")) expect(await agent.stopRun(graph, "1", "a")).toBe(true);
  }
  const messages = await read(graph);
  expect(messages[1]?.text).toContain("word20");
  expect(seen).not.toContain("word1999");
  expect(messages.at(-1)?.text).toBe(NOTE);
  seen = "";
  for await (const text of agent.send(graph, "1", "b", "go on")) seen += text;
  expect(seen).toContain("fine");
});

test("stop before the run begins", async () => {
  const graph = buildAgent(new Scripted({ turns: [ai("fine")] }), [], new MemorySaver());
  expect(await agent.stopRun(graph, "1", "a")).toBe(false);
  const read = async (runId: string) => {
    let seen = "";
    for await (const text of agent.send(graph, "1", runId, "hi")) seen += text;
    return seen;
  };
  expect(await read("a")).not.toContain("fine");
  expect(await read("b")).toContain("fine");
});

test.each([
  ["agent", buildAgent],
  ["own graph", customGraph.build],
])("approvals, %s", async (_, build) => {
  const model = new Scripted({ turns: [ai("", tc("pay", { amount: 1 }), tc("pay", { amount: 2 })), ai("done")] });
  const graph = build(model, [approvals.pay], new MemorySaver()) as unknown as ReactAgent;
  await graph.invoke(say("pay"), { ...CONFIG, control: new Stop() } as object);
  const [one, two] = await approvals.getApprovals(graph, CONFIG);
  expect(await approvals.decide(graph, CONFIG, two!.id, "yes", "a")).toBe(true);
  expect(await approvals.decide(graph, CONFIG, two!.id, "yes", "b")).toBe(false);
  await approvals.afterACrash(graph, CONFIG, "c");
  expect(await approvals.decide(graph, CONFIG, one!.id, "no", "d")).toBe(true);
  const results = (await read(graph)).filter((m) => m.type === "tool");
  expect(results.map((m) => m.text)).toEqual(["The user said no.", "Paid 2."]);
});

test("carry on", async () => {
  const model = new Scripted({ turns: [ai("one two three four five"), ai("done")], delay: 10 });
  const graph = customGraph.build(model, [approvals.pay], new MemorySaver()) as unknown as ReactAgent;
  const signal = AbortSignal.timeout(30);
  await expect(graph.invoke(say(), { ...CONFIG, control: new Stop(), signal } as object)).rejects.toThrow();
  expect(model.seen).toHaveLength(1);
  await approvals.afterACrash(graph, CONFIG, "a");
  expect((await read(graph)).at(-1)?.text).toBe("done");
});

describe("after a crash", () => {
  const MAYBE = "This email may already have been sent. Ask the user to check.";
  let dead = false;
  /** As with `durability: "async"`: the model is then asked again, and its call has a new id. */
  let losesReply = false;
  class Mortal extends MemorySaver {
    override async put(...args: Parameters<MemorySaver["put"]>) {
      const [config, checkpoint] = args;
      const messages = (checkpoint.channel_values.messages ?? []) as BaseMessage[];
      if (losesReply && messages.some((m) => m.type === "ai"))
        return { configurable: { ...config.configurable, checkpoint_id: checkpoint.id } };
      return super.put(...args);
    }

    override async putWrites(...args: Parameters<MemorySaver["putWrites"]>) {
      const isReply = args[1].some(([channel]) => channel === "messages");
      if (!dead && !(losesReply && isReply)) await super.putWrites(...args);
    }
  }

  // The server dies at each point of the tool, and then the run goes on.
  const cases = [
    ["before", 1, "Sent."],
    ["sending", 0, MAYBE],
    ["in send", 1, MAYBE],
    ["sent", 1, "Sent."],
  ] as const;
  test.each(cases.flatMap((one) => [[...one, false] as const, [...one, true] as const]))(
    "an email never goes out twice, dies: %s",
    async (dies, count, result, replyLost) => {
      losesReply = replyLost;
      let died = false;
      const die = (at: unknown) => {
        if (at !== dies || died) return;
        died = dead = true;
        losesReply = false;
        throw new Error("crash");
      };
      class Store extends InMemoryStore {
        override async get(...args: Parameters<InMemoryStore["get"]>) {
          die("before");
          return super.get(...args);
        }
        override async put(...args: Parameters<InMemoryStore["put"]>) {
          await super.put(...args);
          die(args[2]?.status);
        }
      }
      const sent: string[] = [];
      const send = async (invoice: string) => {
        sent.push(invoice);
        die("in send");
      };
      const ask = () => ai("", tc("email_invoice", { invoice: "7" }));
      const model = new Scripted({ turns: [ask(), ...(replyLost ? [ask()] : []), ai("done")] });
      const graph = buildAgent(model, [invoiceTool(new Store(), send)], new Mortal()) as unknown as ReactAgent;
      await expect(graph.invoke(say(), { ...CONFIG, control: new Stop() } as object)).rejects.toThrow("crash");
      dead = false;
      await approvals.afterACrash(graph, CONFIG, "b");
      expect(sent).toHaveLength(count);
      expect((await read(graph)).slice(-2).map((m) => m.text)).toEqual([result, "done"]);
    },
  );

  test.each([false, true])("only a new message doesn't run a tool again: %s", async (newMessage) => {
    let ran = 0;
    const work = async () => {
      ran += 1;
      if (ran > 1) return "worked";
      dead = true;
      throw new Error("crash");
    };
    const model = new Scripted({ turns: [ai("", tc("work")), ai("done")] });
    const tools = [tool(work, { name: "work", schema: z.object({}) })];
    const graph = buildAgent(model, tools, new Mortal()) as unknown as ReactAgent;
    await expect(graph.invoke(say(), { ...CONFIG, control: new Stop() } as object)).rejects.toThrow("crash");
    dead = false;
    if (newMessage) await graph.invoke(say("go on"), { ...CONFIG, control: new Stop() } as object);
    else await approvals.afterACrash(graph, CONFIG, "b");
    const result = (await read(graph)).find((m) => m.type === "tool");
    expect([ran, result?.text]).toEqual(
      newMessage ? [1, "Stopped before it finished. It may or may not have taken effect."] : [2, "worked"],
    );
  });
});

test("counts tokens", async () => {
  const control = new Stop();
  const model = new Scripted({ turns: [ai("fine"), ai(SLOW)], delay: 2 });
  const graph = buildAgent(model, [], new MemorySaver());
  const whole = await tokens.send(graph as unknown as ReactAgent, "2", "x".repeat(400), new Stop());
  expect(whole, "what the provider said").toEqual({ input: 1, output: 1 });
  model.fields.at = [6, () => control.stop()];
  const { input, output } = await tokens.send(graph as unknown as ReactAgent, "1", "x".repeat(400), control);
  const reply = (await read(graph))[1] as AIMessage;
  expect(reply.text).toMatch(/^one two three/);
  expect(reply.usage_metadata, "a stop loses the numbers").toBeUndefined();
  expect(input).toBeGreaterThanOrEqual(100);
  expect(input).toBeLessThanOrEqual(110);
  expect(output).toBe(Math.round(reply.text.length / 4));
});

test("counts tokens of a provider that sends no numbers", async () => {
  const model = new FakeListChatModel({ responses: ["a complete reply"] });
  model.disableStreaming = true;
  const checkpointer = new MemorySaver();
  const graph = createAgent({ model, tools: [], middleware: [stoppableMiddleware({ checkpointer })], checkpointer });
  const { input, output } = await tokens.send(graph as unknown as ReactAgent, "1", "hi", new Stop());
  expect(input).toBeGreaterThan(0);
  expect(output).toBe("a complete reply".length / 4);
});

// The step that works ends, and another server goes on after it. Unless the user had stopped the run.
test.each([false, true])("shutdown, stopped: %s", async (stopped) => {
  let ran = 0;
  const work = async () => {
    ran += 1;
    await new Promise((resolve) => setTimeout(resolve, 100));
    return "worked";
  };
  const slow = tool(work, { name: "slow", schema: z.object({}) });
  const later = vi.fn(async () => {});
  const model = new Scripted({ turns: [ai("", tc("slow")), ai("done")] });
  const graph = buildAgent(model, [slow], new MemorySaver()) as unknown as ReactAgent;
  const run = shutdown.run(graph, CONFIG, say() as never, "a", later);
  await until(() => ran > 0);
  shutdown.shutDown();
  if (stopped) await stop(graph as unknown as Runs, CONFIG, { runId: "a" });
  await run;
  expect(later).toHaveBeenCalledExactlyOnceWith(CONFIG);
  expect(shutdown.running.size).toBe(0);
  await approvals.afterACrash(graph, CONFIG, "b");
  expect((await read(graph)).at(-1)?.text).toBe(stopped ? NOTE : "done");
  expect(ran).toBe(1);
});

describe("background tasks", () => {
  const MANY = "one two three four five six seven eight nine ten";
  const DONE = "<job>The export of 2025 is done: orders.csv</job>";
  const start = (year: number) => tc("start_export", { year });
  const pause = (ms = 60) => new Promise((resolve) => setTimeout(resolve, ms));

  beforeEach(() => {
    vi.spyOn(process.stdout, "write").mockReturnValue(true);
    return () => vi.restoreAllMocks();
  });

  // They end with the reply, also after a stop, and have the time to clean up.
  test.each(["the model writes", "a tool waits for it", "never"])("for one reply, stopped when %s", async (when) => {
    const log: string[] = [];
    let go = () => {};
    const exportOrders = (_: number, signal?: AbortSignal) =>
      new Promise<string>((resolve, reject) => {
        log.push("start");
        go = () => resolve("orders.csv");
        signal?.addEventListener("abort", () => reject(signal.reason));
      });
    const deleteFile = async (year: number) => {
      await pause(200);
      log.push(`deleted ${year}`);
    };
    const { tools, send } = background.forOneReply(exportOrders, deleteFile);
    const collect = ai("", tc("get_export", { year: 2025 }), tc("get_export", { year: 1 }));
    const turns = [ai("", start(2025)), when === "the model writes" ? ai(MANY) : collect, ai("fine")];
    const model = new Scripted({ turns, delay: 10 });
    const graph = buildAgent(model, tools, new MemorySaver()) as unknown as ReactAgent;
    const run = send(graph, "1", "a", "hi");
    await until(() => model.seen.length === 2);
    await pause();
    if (when === "never") go();
    else await stop(graph as unknown as Runs, CONFIG, { runId: "a" });
    await run;
    const texts = (await read(graph)).map((m) => m.text);
    if (when === "never") {
      expect(log).toEqual(["start"]);
      expect(texts.slice(-3)).toEqual(["orders.csv", "You haven't started this export.", "fine"]);
    } else {
      expect(log).toEqual(["start", "deleted 2025"]);
      expect(texts.at(-1)).toBe(NOTE);
    }
  });

  function later(turns: Turn[], more: StructuredToolInterface[] = []) {
    const model = new Scripted({ turns, delay: 10 });
    const ends = new Map<number, () => void>();
    const exportOrders = async (year: number) => {
      await new Promise<void>((resolve) => ends.set(year, resolve));
      expect(currentStop()).toBeUndefined(); // it isn't part of the run
      if (year === 1) throw new TypeError("secret");
      return "orders.csv";
    };
    const build = (tools: StructuredToolInterface[]) =>
      buildAgent(model, [...tools, ...more], new MemorySaver()) as unknown as ReactAgent;
    const { agent: graph, queueOf, startLoop } = background.forLater(exportOrders, build);
    const say = (text: string) => {
      queueOf("1").messages.push(new HumanMessage({ content: text, id: text }));
      startLoop("1");
    };
    const humans = async () => {
      const messages = await read(graph);
      expect(problem(messages)).toBeUndefined();
      return messages.filter((m) => m.type === "human").map((m) => m.text);
    };
    return { model, ends, graph, queue: queueOf("1"), say, humans };
  }

  test("a job that ends later, or fails", async () => {
    const { model, ends, say, humans } = later([ai("", start(2025), start(1)), ai("started"), ai("one"), ai("two")]);
    say("a");
    await until(() => model.seen.length === 2);
    await pause();
    ends.get(2025)!();
    await until(() => model.seen.length === 3);
    ends.get(1)!(); // during that reply, so it comes right after it
    await until(() => model.seen.length === 4);
    await pause();
    expect(await humans()).toEqual(["a", DONE, "<job>The export of 1 failed: TypeError</job>"]);
  });

  test("a job that ends after a stop", async () => {
    const { model, ends, graph, queue, say, humans } = later([ai("", start(2025)), ai(MANY), ai("fine")]);
    say("a");
    await until(() => model.seen.length === 2);
    await queueing.stopAll(graph, CONFIG, queue);
    await pause();
    ends.get(2025)!();
    await until(() => queue.messages.length > 0);
    await pause();
    expect(model.seen).toHaveLength(2);
    say("b");
    await until(() => model.seen.length === 4);
    await pause();
    expect(await humans()).toEqual(["a", NOTE, DONE, "b"]);
  });

  test("a job that ends during an approval", async () => {
    const turns = [ai("", start(2025)), ai("", tc("pay", { amount: 1 })), ai("paid"), ai("fine")];
    const { model, ends, graph, queue, say, humans } = later(turns, [approvals.pay]);
    say("a");
    await vi.waitFor(async () => expect(await openInterrupts(graph, CONFIG)).toHaveLength(1));
    const questions = await openInterrupts(graph, CONFIG);
    ends.get(2025)!();
    await until(() => queue.messages.length > 0);
    await pause();
    expect(await openInterrupts(graph, CONFIG)).toEqual(questions); // the message didn't close the question
    expect(model.seen).toHaveLength(2);
    const command = await resume(graph, { [questions[0]!.id]: "yes" }, CONFIG);
    await graph.invoke(command as never, { ...CONFIG, control: new Stop() } as object);
    await queueing.sendAll(graph, CONFIG, queue);
    expect((await read(graph)).filter((m) => m.type === "tool").at(-1)?.text).toBe("Paid 1.");
    expect(await humans()).toEqual(["a", DONE]);
  });
});

test("queue", async () => {
  const turns = [ai("one two three four five six"), ai("seven"), ai("eight")];
  const graph = buildAgent(new Scripted({ turns, delay: 10 }), [], new MemorySaver());
  let out = "";
  const write = vi.spyOn(process.stdout, "write").mockImplementation((text: unknown) => {
    out += text;
    return true;
  });
  try {
    const [a, b, c] = ["a", "b", "c"].map((id) => new HumanMessage({ content: id, id })) as Three;
    const queue: queueing.Queue = { messages: [a, b], paused: false };
    const run = queueing.sendAll(graph, CONFIG, queue);
    await until(() => out.includes("two"));
    await queueing.sendNow(graph, CONFIG, queue, c);
    await run;
    expect(queue.messages).toEqual([]);
  } finally {
    write.mockRestore();
  }
  const messages = await read(graph);
  expect(messages.filter((m) => m.type === "human").map((m) => m.text)).toEqual(["a", NOTE, "c", "b"]);
  expect(messages[1]?.text).not.toContain("six");
});

test("a queue that the user stops, or that waits for a decision", async () => {
  const turns = [ai("one two three four five six"), ai("", tc("pay", { amount: 1 })), ai("done"), ai("last")];
  const graph = buildAgent(new Scripted({ turns, delay: 10 }), [approvals.pay], new MemorySaver());
  let out = "";
  const write = vi.spyOn(process.stdout, "write").mockImplementation((text: unknown) => {
    out += text;
    return true;
  });
  try {
    const messages = ["a", "b", "c"].map((id) => new HumanMessage({ content: id, id }));
    const queue: queueing.Queue = { messages, paused: false };
    const run = queueing.sendAll(graph, CONFIG, queue);
    await until(() => out.includes("two"));
    await queueing.stopAll(graph, CONFIG, queue);
    await run;
    expect(queue.messages.map((m) => m.text)).toEqual(["b", "c"]);
    await queueing.sendAll(graph, CONFIG, queue);
    expect(queue.messages.map((m) => m.text)).toEqual(["c"]);
    const [one] = await approvals.getApprovals(graph, CONFIG);
    expect(await approvals.decide(graph, CONFIG, one!.id, "yes", "d")).toBe(true);
    await queueing.sendAll(graph, CONFIG, queue);
  } finally {
    write.mockRestore();
  }
  expect((await read(graph)).at(-1)?.text).toBe("last");
});

test.each(["yes", "no"])("approvals with LangChain's middleware: %s", async (answer) => {
  const ran: number[] = [];
  const quick = tool(async ({ n }) => String(ran.push(n)), { name: "quick", schema: z.object({ n: z.number() }) });
  const model = new Scripted({ turns: [ai("", tc("quick", { n: 1 }), tc("quick", { n: 2 })), ai("done")] });
  const checkpointer = new MemorySaver();
  const asks = humanInTheLoopMiddleware({ interruptOn: { quick: true } });
  const middleware = [asks, stoppableMiddleware({ checkpointer })];
  const graph = createAgent({ model, tools: [quick], middleware, checkpointer }) as unknown as ReactAgent;
  await graph.invoke(say(), { ...CONFIG, control: new Stop() } as object);
  answers.push(answer, answer);
  const command = await resume(graph, await approvals.askAboutToolCalls(graph, CONFIG), CONFIG);
  await graph.invoke(command, { ...CONFIG, control: new Stop() } as object);
  expect(ran.sort()).toEqual(answer === "yes" ? [1, 2] : []);
});

describe("web", () => {
  const request = (runId: string, text: string) =>
    new Request("http://test", { method: "POST", body: JSON.stringify({ runId, text }) });

  test("stop, and send the next message", async () => {
    const story = "one two three four five ".repeat(300);
    const at: [number, () => void] = [20, () => void web.stopRun(graph, "1", "a")];
    const model = new Scripted({ turns: [ai(story), ai("fine")], delay: 5, at });
    const graph = buildAgent(model, [], new MemorySaver());
    const reply = await web.send(graph, "1", request("a", "hi"));
    const text = await reply.text();
    expect(text).toMatch(/^one two/);
    expect(text).not.toContain("stopped");
    expect(text.length).toBeLessThan(story.length);
    expect((await (await web.send(graph, "1", request("b", "go on"))).text()).trim()).toBe("fine");
  });

  test("goes on when the page is closed", async () => {
    const model = new Scripted({ turns: [ai("one two three four five")], delay: 20 });
    const graph = buildAgent(model, [], new MemorySaver());
    const reader = (await web.send(graph, "1", request("a", "hi"))).body!.getReader();
    await reader.read();
    await reader.cancel();
    await vi.waitFor(async () => expect((await read(graph)).at(-1)?.text.trim()).toBe("one two three four five"));
  });
});

test.each([true, false])("a node of your own, stopped: %s", async (stopped) => {
  customGraph.sent.length = 0;
  const graph = new StateGraph(MessagesAnnotation).addNode("email", customGraph.emailReply).addEdge(START, "email");
  const control = new Stop();
  if (stopped) control.stop();
  await graph.compile().invoke({ messages: [new AIMessage("a reply")] }, { control });
  expect(customGraph.sent).toEqual(stopped ? [] : ["a reply"]);
});

test.each(["middleware", "control"])("without %s, a stop does nothing", async (missing) => {
  const checkpointer = new MemorySaver();
  const model = new Scripted({ turns: [ai("one two three four five six seven eight")], delay: 20 });
  const middleware = missing === "middleware" ? [] : [stoppableMiddleware({ checkpointer })];
  const graph = createAgent({ model, tools: [], middleware, checkpointer }) as unknown as ReactAgent;
  const control = missing === "control" ? {} : { control: new Stop({ runId: "a" }) };
  const run = graph.invoke(say(), { ...CONFIG, ...control } as object);
  await until(() => model.seen.length > 0);
  expect(await stop(graph, CONFIG, { runId: "a" })).toBe(false);
  await run;
  expect((await read(graph)).at(-1)?.text.trim()).toMatch(/eight$/);
});

test("what the stream sends after a stop", async () => {
  const story = "one two three four five ".repeat(300);
  const control = new Stop();
  const model = new Scripted({ turns: [ai(story)], delay: 5, at: [20, () => control.stop()] });
  const graph = buildAgent(model, [], new MemorySaver());
  const seen = [];
  const options = { ...CONFIG, control, streamMode: "messages" as const };
  for await (const [token] of await graph.stream(say(), options)) seen.push(markOf(token));
  expect(seen.at(-1)).toBe("note");
  expect(seen.slice(0, -1).filter(Boolean)).toEqual([]);
  expect(control.stopped).toBe(true);
});

test("two decisions at once", async () => {
  const model = new Scripted({ turns: [ai("", tc("pay", { amount: 1 }), tc("pay", { amount: 2 })), ai("done")] });
  const graph = buildAgent(model, [approvals.pay], new MemorySaver());
  await graph.invoke(say("pay"), { ...CONFIG, control: new Stop() } as object);
  const [one, two] = await approvals.getApprovals(graph, CONFIG);
  const decisions = [one, one, two].map((q, i) => approvals.decide(graph, CONFIG, q!.id, "yes", String(i)));
  expect(await Promise.all(decisions)).toEqual([true, false, true]);
  const results = (await read(graph)).filter((m) => m.type === "tool");
  expect(results.map((m) => m.text)).toEqual(["Paid 1.", "Paid 2."]);
  expect(approvals.busy.size).toBe(0);
});

test.each([{ to: "Ann", amount: 5 }, { to: "Bob", amount: 5 }, null])(
  "a tool that checks what was approved: %j",
  async (approved) => {
    const model = new Scripted({ turns: [ai("", tc("transfer", { to: "Ann", amount: 5 })), ai("done")] });
    const graph = buildAgent(model, [approvals.transfer], new MemorySaver());
    await graph.invoke(say("pay"), { ...CONFIG, control: new Stop() } as object);
    const [pending] = await openInterrupts(graph, CONFIG);
    const command = await resume(graph, { [pending!.id]: { approved } }, CONFIG);
    await graph.invoke(command, { ...CONFIG, control: new Stop() } as object);
    const result = (await read(graph)).find((m) => m.type === "tool")?.text;
    expect(result).toBe(approved?.to === "Ann" ? "Sent 5 to Ann." : "The user didn't approve this.");
  },
);

describe("subagents", () => {
  const long = "one two three four five ".repeat(300); // takes 7 seconds, at 5 ms for each word
  const stopWhen = async (graph: Runs, condition: () => boolean) => {
    const control = new Stop();
    const began = performance.now();
    const run = graph.invoke({ messages: [new HumanMessage("hi")] }, { ...CONFIG, control });
    await until(condition);
    control.stop();
    await run;
    expect(performance.now() - began).toBeLessThan(3000);
  };

  test.each([true, false])("stop with the run, deepagents: %s", async (deep) => {
    const call = deep
      ? tc("task", { description: "d", subagent_type: "researcher" })
      : tc("research", { question: "q" });
    const model = new Scripted({ turns: [ai("", call), ai("fine")] });
    const small = new Scripted({ turns: [ai(long)], delay: 5 });
    const build = deep ? subagents.buildDeepAgent : subagents.buildAgent;
    const graph = build(model, small, new MemorySaver()) as unknown as Runs;
    await stopWhen(graph, () => small.seen.length > 0);
    expect((await read(graph))[2]?.text).toContain("may or may not");
    await graph.invoke({ messages: [new HumanMessage("go on")] }, { ...CONFIG, control: new Stop() });
    expect((await read(graph)).at(-1)?.text).toBe("fine");
  });

  test("a memory", async () => {
    let working = false;
    const wait = async () => {
      working = true;
      await new Promise((resolve) => setTimeout(resolve, 1000));
      return "never";
    };
    const slow = tool(wait, { name: "slow", schema: z.object({}) });
    const small = new Scripted({ turns: [ai("", tc("slow")), ai("second")] });
    const researcher = subagents.researcherWithMemory(small, [slow]);
    const research = tool(
      async ({ question }) =>
        (await researcher.invoke({ messages: [new HumanMessage(question)] })).messages.at(-1)?.text,
      { name: "research", schema: z.object({ question: z.string() }) },
    );
    const turns = [
      ai("", tc("research", { question: "one" })),
      ai("", tc("research", { question: "two" })),
      ai("fine"),
    ];
    const graph = buildAgent(new Scripted({ turns }), [research], new MemorySaver());
    await stopWhen(graph as unknown as Runs, () => working);
    await graph.invoke({ messages: [new HumanMessage("again")] }, { ...CONFIG, control: new Stop() } as object);
    expect(small.seen[1]?.map((m) => m.type)).toEqual(["human", "ai", "tool", "human"]);
  });
});

test.each([
  ["an agent", repair.build],
  ["a graph", (model: Scripted, _: StructuredToolInterface[], saver: MemorySaver) => repair.buildGraph(model, saver)],
])("repairs a thread with %s", async (_, build) => {
  const slow = tool(() => new Promise<string>((done) => setTimeout(done, 200, "found")), {
    name: "slow",
    description: "Look something up.",
    schema: z.object({}),
  });
  const checkpointer = new MemorySaver();
  const model = new Scripted({ turns: [ai("", tc("slow")), ai("fine"), ai("fine")] });
  const plain = createAgent({ model, tools: [slow], checkpointer });
  const cancel = new AbortController();
  const run = plain.invoke(say(), { ...CONFIG, signal: cancel.signal });
  setTimeout(() => cancel.abort(), 50);
  await expect(run).rejects.toThrow();
  await plain.invoke(say("hello?"), CONFIG);
  expect(problem(model.seen.at(-1) ?? [])).toBeDefined();

  await (build(model, [slow], checkpointer) as unknown as Runs).invoke(say("again"), CONFIG);
  expect(problem(model.seen.at(-1) ?? [])).toBeUndefined();
  const messages = await read(plain);
  expect(problem(messages)).toBeUndefined();
  expect(messages[2]?.text).toBe("Stopped before it finished. It may or may not have taken effect.");
});
