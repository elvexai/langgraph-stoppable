/** Stops and runs that several servers know about, through the checkpointer. */

import { type ChildProcess, spawn, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import type { RunnableConfig } from "@langchain/core/runnables";
import { DynamicStructuredTool, tool } from "@langchain/core/tools";
import {
  type BaseCheckpointSaver,
  interrupt,
  MemorySaver,
  MessagesAnnotation,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { type AgentMiddleware, createAgent, createMiddleware, humanInTheLoopMiddleware } from "langchain";
import { carryOn, markOf, openInterrupts, resume, Stop, stop, ThreadBusy, toolCall } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test, vi } from "vitest";
import { z } from "zod";
import { here, idAfter, Runs, times } from "../src/shared.js";
import { ai, problem, Scripted, type Turn, tc } from "./fakes.js";
import { CONFIG, messagesOf, type Runs as RunsGraph, SLOW, say, until } from "./helpers.js";
import { database, dropDatabase, KINDS, openSaver, POSTGRES } from "./savers.js";

const before = { ...times };

/** Nobody here knows that it's one process, and dead servers are noticed sooner. */
beforeEach(() => {
  vi.spyOn(here, "set").mockReturnValue(here);
  Object.assign(times, { beat: 50, dead: 400, poll: 10 });
});
afterEach(() => {
  vi.restoreAllMocks();
  Object.assign(times, before);
});
afterAll(dropDatabase);

function agent(
  checkpointer: BaseCheckpointSaver,
  turns: Turn[],
  tools: ReturnType<typeof makeTool>[] = [],
  middleware: AgentMiddleware[] = [],
) {
  const model = new Scripted({ turns, delay: 4 });
  const all = [...middleware, stoppableMiddleware({ checkpointer })];
  return createAgent({ model, tools, middleware: all, checkpointer }) as unknown as RunsGraph;
}

const makeTool = (name: string, run: (args: { n?: number }, config: RunnableConfig) => Promise<string>) =>
  tool(run as never, { name, description: name, schema: z.object({ n: z.number().optional() }) });

const forever = (signal?: AbortSignal) =>
  new Promise<string>((_, reject) => signal?.addEventListener("abort", () => reject(signal.reason)));

async function run(
  graph: RunsGraph,
  input: unknown = say(),
  seen?: (text: string) => Promise<void>,
  { runId, ...options }: { runId?: string; signal?: AbortSignal; durability?: "sync" | "exit" } = {},
) {
  const control = new Stop({ checkEvery: 10, runId });
  const stream = await graph.stream(input, { ...CONFIG, control, streamMode: "messages", ...options });
  for await (const part of stream) await seen?.((part as [{ text: string }])[0].text);
  return control;
}

function clicking(graph: RunsGraph) {
  const clicks: boolean[] = [];
  const seen = async (text: string) => {
    if (text.includes("two") && !clicks.length) clicks.push(await stop(graph as never, CONFIG));
  };
  return { clicks, seen };
}

const texts = async (graph: RunsGraph) => (await messagesOf(graph)).map((m) => m.text);
const marks = async (graph: RunsGraph) => (await messagesOf(graph)).map((m) => markOf(m));

describe.each(KINDS)("%s", (kind) => {
  let saver: BaseCheckpointSaver;
  let close: () => Promise<void>;
  beforeEach(async () => {
    ({ saver, close } = await openSaver(kind));
  });
  afterEach(() => close());
  const last = () => new Runs(saver, "1").read();

  test("stops a reply", async () => {
    const graph = agent(saver, [ai(SLOW.repeat(20)), ai("fine")]);
    const { clicks, seen } = clicking(graph);
    await run(graph, say(), seen);
    expect(clicks).toEqual([true]);
    expect(await marks(graph)).toEqual([undefined, undefined, "note"]);
    await run(graph, say("next"));
    expect((await texts(graph)).slice(-2)).toEqual(["next", "fine"]);
  });

  test("stops parallel tools", async () => {
    let started = 0;
    const work = makeTool("work", (_, { signal }) => {
      started += 1;
      return forever(signal);
    });
    const graph = agent(saver, [ai("", tc("work"), tc("work"), tc("work")), ai("no")], [work]);
    const running = run(graph);
    await until(() => started === 3);
    expect(await stop(graph as never, CONFIG)).toBe(true);
    await running;
    expect((await marks(graph)).slice(2)).toEqual(["unfinished", "unfinished", "unfinished", "note"]);
    expect(problem(await messagesOf(graph))).toBeUndefined();
  });

  test("stops a subagent", async () => {
    const model = new Scripted({ turns: [ai(SLOW.repeat(20))], delay: 4 });
    const inner = createAgent({ model, tools: [], middleware: [stoppableMiddleware()] });
    const ask = makeTool("ask", async (_, config) => {
      const result = (await inner.invoke(say(), config)) as unknown as { messages: { text: string }[] };
      return result.messages.at(-1)?.text ?? "";
    });
    const graph = agent(saver, [ai("", tc("ask")), ai("no")], [ask]);
    const running = run(graph);
    await until(() => model.seen.length > 0);
    expect(await stop(graph as never, CONFIG)).toBe(true);
    await running;
    expect((await marks(graph)).at(-1)).toBe("note");
    expect(await texts(graph)).not.toContain("no");
  });

  test("nothing to stop, and a late click", async () => {
    const graph = agent(saver, [ai("fine")]);
    expect(await stop(graph as never, CONFIG)).toBe(false);
    await run(graph);
    expect(await stop(graph as never, CONFIG)).toBe(false);
    await run(graph, say("next"));
    expect(await texts(graph)).toEqual(["hi", "fine", "next", "fine"]);
  });

  test("an interrupt is not work", async () => {
    const pay = makeTool("pay", async () => "paid");
    const asks = humanInTheLoopMiddleware({ interruptOn: { pay: true } });
    const graph = agent(saver, [ai("", tc("pay")), ai("done")], [pay], [asks as AgentMiddleware]);
    await run(graph);
    const [pending] = await openInterrupts(graph as never, CONFIG);
    expect(await stop(graph as never, CONFIG)).toBe(false);
    const yes = { [pending?.id as string]: { decisions: [{ type: "approve" }] } };
    await run(graph, await resume(graph as never, yes, CONFIG));
    expect((await texts(graph)).slice(-2)).toEqual(["paid", "done"]);
  });

  test("a broken run is not work", async () => {
    const work = makeTool("work", async () => {
      throw new Error("broken");
    });
    const fails = { name: "Fails", wrapToolCall: () => Promise.reject(new Error("broken")) } as AgentMiddleware;
    const graph = agent(saver, [ai("", tc("work")), ai("fine")], [work], [fails]);
    await expect(run(graph)).rejects.toThrow("broken");
    expect((await last())?.working).toBe(false);
    await run(graph, say("next"));
    expect((await texts(graph)).at(-1)).toBe("fine");
  });

  test("a second run is refused", async () => {
    const [first, second] = [agent(saver, [ai(SLOW.repeat(8))]), agent(saver, [ai("me too")])];
    const refused: unknown[] = [];
    await run(first, say(), async (text) => {
      if (!text.includes("two") || refused.length) return;
      refused.push(await run(second, say("again")).catch((e) => e));
    });
    expect(refused[0]).toBeInstanceOf(ThreadBusy);
    expect(new Error("other") instanceof ThreadBusy).toBe(false);
    expect(await texts(first)).toEqual(["hi", SLOW.repeat(8)]);
    await run(second, say("again"));
    expect((await texts(first)).slice(-2)).toEqual(["again", "me too"]);
  });

  /** A server that dies in the middle of a tool, maybe after the user pressed stop. */
  async function died(stopIt: boolean, then = "done", wait = 0, runId?: string) {
    let calls = 0;
    const deadly = makeTool("deadly", (_, { signal }) => (++calls === 1 ? forever(signal) : Promise.resolve("worked")));
    const graph = agent(saver, [ai("", tc("deadly")), ai(then)], [deadly]);
    const controller = new AbortController();
    const running = run(graph, say(), undefined, { runId, signal: controller.signal, durability: "sync" }).catch(
      () => {},
    );
    await until(() => calls === 1);
    if (stopIt) await new Runs(saver, "1").stop((await last())?.id as string);
    const lost = vi.spyOn(saver, "put").mockRejectedValue(new Error("gone"));
    const quiet = vi.spyOn(console, "warn").mockImplementation(() => {});
    if (wait) await new Promise((done) => setTimeout(done, wait));
    controller.abort();
    await running;
    await until(() => quiet.mock.calls.some(([text]) => text.includes("stopped working")));
    lost.mockRestore();
    quiet.mockRestore();
    expect((await last())?.working).toBe(true);
    times.dead = 100; // no other server lives here
    return graph;
  }

  test("goes on after a crash", async () => {
    const graph = await died(false);
    const began = performance.now();
    await run(graph, await carryOn(graph as never, CONFIG));
    expect((await texts(graph)).slice(-2)).toEqual(["worked", "done"]);
    expect(performance.now() - began).toBeGreaterThan(times.dead * 0.9);
  });

  test("a stop survives a crash", async () => {
    const graph = await died(true, "no");
    await carryOn(graph as never, CONFIG);
    await run(graph, await carryOn(graph as never, CONFIG));
    expect((await marks(graph)).slice(2)).toEqual(["unfinished", "note"]);
    expect((await last())?.stopped).toBe(true);
  });

  // The run may have seen the stop already, and saved a part of the step. Then `state.next` can be empty.
  test.each([3, 6, 9, 12, 15, 18, 21])("a stop survives a crash, %i ms after it", async (wait) => {
    const graph = await died(true, "no", wait);
    await run(graph, await carryOn(graph as never, CONFIG));
    expect(await texts(graph)).not.toContain("worked");
    expect(await texts(graph)).not.toContain("no");
  });

  test("a new message after a stop and a crash", async () => {
    const graph = await died(true, "fine");
    await carryOn(graph as never, CONFIG);
    await run(graph, say("next"));
    expect((await texts(graph)).at(-1)).toBe("fine");
    expect(problem(await messagesOf(graph))).toBeUndefined();
  });

  test("doesn't wait for a dead server", async () => {
    const graph = await died(false, "no", 0, "a");
    expect(await stop(graph as never, CONFIG, { runId: "a", wait: 5000 })).toBe(true);
  });

  test("a stop by id after the crash", async () => {
    // The server is dead, but nobody knows yet. The id is of the run that died, and the next one has another.
    const graph = await died(false, "no", 0, "a");
    expect(await stop(graph as never, CONFIG, { runId: "b" })).toBe(false);
    expect(await stop(graph as never, CONFIG, { runId: "a" })).toBe(true);
    const input = await carryOn(graph as never, CONFIG);
    expect((await run(graph, input, undefined, { runId: "c" })).stopped).toBe(true);
    expect((await marks(graph)).slice(2)).toEqual(["unfinished", "note"]);
  });

  test("stops only its own thread", async () => {
    // Two conversations at the same time
    const graph = agent(saver, [ai(SLOW.repeat(8))]);
    const other = { configurable: { thread_id: "2" } };
    const going = graph.invoke(say(), { ...other, control: new Stop({ checkEvery: 10 }) });
    const { clicks, seen } = clicking(graph);
    expect((await run(graph, say(), seen)).stopped).toBe(true);
    expect(clicks).toEqual([true]);
    const { messages } = (await going) as { messages: { text: string }[] };
    expect(messages.at(-1)?.text).toBe(SLOW.repeat(8));
  });

  test("a second run is refused with all its tools", async () => {
    // Only the first of them looks for another run. The others wait for what it finds.
    const did: string[] = [];
    const calls = ["1", "2", "3"].map((id) => ({ id, name: "pay", args: {} }));
    const second = new StateGraph(MessagesAnnotation)
      .addNode("tools", async () => ({
        messages: await Promise.all(calls.map((call) => toolCall(call, async () => void did.push(call.id) as never))),
      }))
      .addEdge(START, "tools")
      .compile({ checkpointer: saver }) as unknown as RunsGraph;
    const refused: unknown[] = [];
    await run(agent(saver, [ai(SLOW.repeat(8))]), say(), async (text) => {
      if (!text.includes("two") || refused.length) return;
      refused.push(await run(second, say("again")).catch((e) => e));
    });
    expect(refused[0]).toBeInstanceOf(ThreadBusy);
    expect(did).toEqual([]);
  });

  // Tools that had finished before a run broke off
  test.each([
    ["stop", "sync"],
    ["stop", "exit"],
    ["cancel", "sync"],
    ["cancel", "exit"],
  ] as const)("real results after a %s, %s", async (how, durability) => {
    let done = false;
    const quick = makeTool("quick", async () => {
      done = true;
      return "real";
    });
    const slow = makeTool("slow", (_, { signal }) => forever(signal));
    const graph = agent(saver, [ai("", tc("quick"), tc("slow")), ai("fine")], [quick, slow]);
    const cancel = new AbortController();
    const running = run(graph, say(), undefined, { signal: cancel.signal, durability }).catch(() => {});
    await until(() => done);
    await new Promise((resolve) => setTimeout(resolve, 50)); // LangGraph saves the result
    if (how === "stop") expect(await stop(graph as never, CONFIG)).toBe(true);
    else cancel.abort();
    await running;
    // LangGraph.js says that an aborted run has ended before it has saved it
    while (!(await messagesOf(graph))?.length) await new Promise((resolve) => setTimeout(resolve, 10));
    await run(graph, say("next"), undefined, { durability });
    // A known limitation. If this one fails, it's better than the docs say
    const lost = kind === "shallow" && how === "cancel" && durability === "sync";
    const messages = await messagesOf(graph);
    expect(messages.slice(2, 4).map((m) => markOf(m) ?? m.text)).toEqual([lost ? "unfinished" : "real", "unfinished"]);
    expect(messages.at(-1)?.text).toBe("fine");
    expect(problem(messages)).toBeUndefined();
  });

  test("a click for an earlier run", async () => {
    const graph = agent(saver, [ai("fine"), ai(SLOW), ai(SLOW.repeat(20))]);
    await run(graph, say(), undefined, { runId: "a" });
    const clicks: boolean[] = [];
    const click = (runId: string) => async (text: string) => {
      if (text.includes("two") && !clicks.length) clicks.push(await stop(graph as never, CONFIG, { runId }));
    };
    expect((await run(graph, say("next"), click("a"), { runId: "b" })).stopped).toBe(false);
    expect(clicks.splice(0)).toEqual([false]);
    expect((await texts(graph)).at(-1)).toBe(SLOW);
    expect((await run(graph, say("next"), click("c"), { runId: "c" })).stopped).toBe(true);
    expect(clicks).toEqual([true]);
  });

  test("a click before the run", async () => {
    const graph = agent(saver, [ai("fine")]);
    expect(await stop(graph as never, CONFIG, { runId: "a" })).toBe(false);
    expect((await run(graph, say(), undefined, { runId: "a" })).stopped).toBe(true);
    expect(await marks(graph)).toEqual([undefined, "note"]); // the model wasn't even called
    expect((await run(graph, say("next"), undefined, { runId: "b" })).stopped).toBe(false);
    expect((await texts(graph)).at(-1)).toBe("fine");
  });

  test("a click for the next run while one works", async () => {
    const graph = agent(saver, [ai(SLOW), ai("no")]);
    const working: unknown[] = [];
    const early = async (text: string) => {
      if (!text.includes("two") || working.length) return;
      expect(await stop(graph as never, CONFIG, { runId: "b" })).toBe(false);
      working.push((await last())?.working);
    };
    expect((await run(graph, say(), early, { runId: "a" })).stopped).toBe(false);
    expect(working).toEqual([true]);
    expect((await run(graph, say("next"), undefined, { runId: "b" })).stopped).toBe(true);
  });

  test("a click while the run begins", async () => {
    for (let wait = 0; wait < 12; wait++) {
      const graph = agent(saver, [ai(SLOW.repeat(20))]);
      const running = run(graph, say(), undefined, { runId: `run ${wait}` });
      await new Promise((resolve) => setTimeout(resolve, wait));
      await stop(graph as never, CONFIG, { runId: `run ${wait}` });
      expect((await running).stopped).toBe(true);
    }
  });

  test("a run that was away leaves the next one alone", async () => {
    const graph = agent(saver, [ai(SLOW.repeat(3))]);
    const runs = new Runs(saver, "1");
    const newer = "ffffffff-ffff-6fff-8000-000000000000";
    let began = false;
    const control = await run(graph, say(), async (text) => {
      if (!text.includes("two") || began) return;
      began = true;
      // The slow one may just be saving, and write over it once more. A real one puts itself back then
      for (let i = 0; i < 5; i++) {
        await runs.write(newer, 0, true);
        await new Promise((resolve) => setTimeout(resolve, times.beat * 2));
        if ((await last())?.id === newer) break;
      }
      await runs.stop(newer);
    });
    expect(began).toBe(true);
    expect(control.stopped, "took the stop of the other one").toBe(false);
    expect(await last(), "wrote over the other one").toMatchObject({ id: newer, working: true, stopped: true });
  });

  test("comes back after a run that was away", async () => {
    const graph = agent(saver, [ai(SLOW.repeat(20))]);
    const clicks: boolean[] = [];
    const control = await run(graph, say(), async (text) => {
      if (!text.includes("two") || clicks.length) return;
      await new Runs(saver, "1").write("00000000-0000-6000-8000-000000000000", 0, false);
      await new Promise((resolve) => setTimeout(resolve, 100));
      clicks.push(await stop(graph as never, CONFIG));
    });
    expect(clicks).toEqual([true]);
    expect(control.stopped).toBe(true);
  });

  test("goes away with the thread", async () => {
    const graph = agent(saver, [ai("fine")]);
    await run(graph);
    expect((await last())?.working).toBe(false);
    await saver.deleteThread("1");
    expect(await last()).toBeUndefined();
  });
});

test("in this process it doesn't wait", async () => {
  vi.mocked(here.set).mockRestore();
  const graph = agent(new MemorySaver(), [ai(SLOW.repeat(200))]); // 6 seconds
  const { clicks, seen } = clicking(graph);
  const control = new Stop({ checkEvery: 30_000 });
  const began = performance.now();
  for await (const part of await graph.stream(say(), { ...CONFIG, control, streamMode: "messages" })) {
    await seen((part as [{ text: string }])[0].text);
  }
  expect(clicks).toEqual([true]);
  expect(performance.now() - began).toBeLessThan(3000);
  expect(here.size).toBe(0);
});

/** The run ends at once, but nothing can end this tool. */
function deafAgent(ms: number) {
  const deaf = new DynamicStructuredTool({
    name: "deaf",
    description: "deaf",
    schema: z.object({}),
    func: () => new Promise<string>((resolve) => setTimeout(resolve, ms, "done")),
  });
  return agent(new MemorySaver(), [ai("", tc("deaf")), ai("fine")], [deaf as never]);
}

test.each(["this process", "another one"])("a tool that ignores that the run was cancelled, in %s", async (where) => {
  if (where === "this process") vi.mocked(here.set).mockRestore();
  const graph = deafAgent(6000);
  const cancel = new AbortController();
  setTimeout(() => cancel.abort(), 200);
  const began = performance.now();
  await expect(run(graph, say(), undefined, { signal: cancel.signal })).rejects.toThrow();
  await run(graph, say("next"));
  expect((await texts(graph)).at(-1)).toBe("fine");
  expect(performance.now() - began).toBeLessThan(4000);
  expect(here.size).toBe(0);
});

test("a click while the very first run is being saved", async () => {
  const saver = new MemorySaver();
  const saving = new Runs(saver, "1").write(idAfter(undefined), 1, true);
  expect(await stop(agent(saver, []) as never, CONFIG)).toBe(false);
  await saving;
});

test("without looking, and without a checkpointer", async () => {
  const saver = new MemorySaver();
  await agent(saver, [ai("fine")]).invoke(say(), { ...CONFIG, control: new Stop({ checkEvery: null }) });
  expect(await new Runs(saver, "1").read()).toBeUndefined();
  const graph = createAgent({
    model: new Scripted({ turns: [ai("fine")] }),
    tools: [],
    middleware: [stoppableMiddleware()],
  });
  await graph.invoke(say(), { control: new Stop() } as never);
  await expect(stop(graph as never, CONFIG)).rejects.toThrow("checkpointer");
});

test.each(["getTuple", "put"] as const)("a checkpointer whose %s fails for a while", async (broken) => {
  let failing = false;
  const saver = new MemorySaver();
  const real = saver[broken].bind(saver) as (...args: unknown[]) => Promise<never>;
  vi.spyOn(saver, broken).mockImplementation(async (...args: unknown[]) => {
    const { configurable } = args[0] as RunnableConfig;
    if (failing && configurable?.checkpoint_ns === "__stoppable__") throw new Error("gone");
    return real(...args);
  });
  const warned = vi.spyOn(console, "warn").mockImplementation(() => {});
  const graph = agent(saver, [ai(SLOW.repeat(40))]);
  let steps = 0;
  await run(graph, say(), async () => {
    steps += 1;
    if (steps === 10) failing = true;
    if (steps !== 60) return;
    failing = false;
    expect(await stop(graph as never, CONFIG)).toBe(true);
  });
  expect((await marks(graph)).at(-1)).toBe("note");
  expect(warned.mock.calls.filter(([text]) => text.includes("Trying again"))).toHaveLength(1);
});

/** Runs `before` when we save or read, and not when LangGraph does. */
function ours(before: (what: "read" | "save", working: unknown) => Promise<void> | void) {
  const saver = new MemorySaver();
  const mine = (config: RunnableConfig) => config.configurable?.checkpoint_ns === "__stoppable__";
  const [get, put] = [saver.getTuple.bind(saver), saver.put.bind(saver)];
  vi.spyOn(saver, "getTuple").mockImplementation(async (config) => {
    if (mine(config)) await before("read", undefined);
    return get(config);
  });
  vi.spyOn(saver, "put").mockImplementation(async (...args) => {
    if (mine(args[0])) await before("save", (args[2] as { stoppable_working?: boolean }).stoppable_working);
    return put(...args);
  });
  return saver;
}

test("saves the run at the next step if it couldn't before", async () => {
  let failures = 1;
  const saver = ours(() => {
    if (failures-- > 0) throw new Error("gone");
  });
  const warned = vi.spyOn(console, "warn").mockImplementation(() => {});
  const quick = makeTool("quick", async () => "ok");
  const graph = agent(saver, [ai("", tc("quick")), ai(SLOW.repeat(20))], [quick]);
  const { clicks, seen } = clicking(graph);
  expect((await run(graph, say(), seen)).stopped).toBe(true);
  expect(clicks).toEqual([true]);
  expect(warned).toHaveBeenCalledOnce();
});

describe.each([
  ["read", 1],
  ["save", 2],
  ["look for an early stop", 3],
])("the first %s of a run fails", (_, at) => {
  function failsOnce() {
    const saver = new MemorySaver();
    let left = at;
    const count = (config: RunnableConfig) => {
      if (!config.configurable?.checkpoint_ns?.startsWith("__stoppable__")) return;
      left -= 1;
      if (left === 0) throw new Error("gone");
    };
    const [get, put] = [saver.getTuple.bind(saver), saver.put.bind(saver)];
    vi.spyOn(saver, "getTuple").mockImplementation(async (config) => {
      count(config);
      return get(config);
    });
    vi.spyOn(saver, "put").mockImplementation(async (...args) => {
      count(args[0]);
      return put(...args);
    });
    return saver;
  }

  test("a stop arrives in the first call already", async () => {
    const warned = vi.spyOn(console, "warn").mockImplementation(() => {});
    const graph = agent(failsOnce(), [ai(SLOW.repeat(60)), ai("fine")]); // 1.9 seconds
    let clicked = 0;
    const control = await run(
      graph,
      say(),
      async (text) => {
        if (!text.includes("two") || clicked) return;
        clicked = performance.now();
        await stop(graph as never, CONFIG, { runId: "a" });
      },
      { runId: "a" },
    );
    expect(control.stopped).toBe(true);
    expect(performance.now() - clicked).toBeLessThan(1000);
    expect((await marks(graph)).at(-1)).toBe("note");
    expect(warned).toHaveBeenCalledOnce();
    expect((await run(graph, say("next"), undefined, { runId: "b" })).stopped).toBe(false);
  });

  test("the run doesn't wait for itself", async () => {
    times.dead = 3000;
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const quick = makeTool("quick", async () => "ok");
    const graph = agent(failsOnce(), [ai("", tc("quick")), ai("fine")], [quick]);
    const began = performance.now();
    expect((await run(graph, say(), undefined, { runId: "a" })).stopped).toBe(false);
    expect(performance.now() - began).toBeLessThan(1000);
    expect((await texts(graph)).at(-1)).toBe("fine");
  });
});

test("doesn't wait for a checkpointer that is slow at the end", async () => {
  const usual = times.patience;
  times.patience = 50;
  let goOn = () => {};
  const slow = new Promise<void>((resolve) => {
    goOn = resolve;
  });
  const graph = agent(
    ours((what, working) => (what === "save" && !working ? slow : undefined)),
    [ai("fine")],
  );
  const began = performance.now();
  await run(graph);
  expect(performance.now() - began).toBeLessThan(usual);
  goOn();
});

test("ids grow when a clock is behind", () => {
  const last = "ffffffff-ffff-6fff-bfff-ffffffffff0f";
  expect(idAfter(last)).toBe("ffffffff-ffff-6fff-bfff-ffffffffff10");
  expect(idAfter(undefined) < last).toBe(true);
});

describe.runIf(POSTGRES)("real processes", { timeout: 30_000 }, () => {
  const root = fileURLToPath(new URL("..", import.meta.url));
  let built: string;
  let url: string;
  const started: ChildProcess[] = [];
  beforeAll(async () => {
    built = mkdtempSync(`${root}node_modules/.stoppable-`); // here, so that it finds the packages it needs
    const args = ["node_modules/typescript/bin/tsc", "-p", "tsconfig.build.json", "--outDir", built];
    const { status, stdout } = spawnSync(process.execPath, args, { cwd: root });
    if (status !== 0) throw new Error(String(stdout));
  }, 30_000);
  afterAll(() => rmSync(built, { recursive: true }));
  beforeEach(async () => {
    ({ url } = await database());
  });
  afterEach(() => {
    for (const process of started.splice(0)) process.kill("SIGKILL");
  });

  function start(what: string) {
    const file = fileURLToPath(new URL("./server.mjs", import.meta.url));
    const process_ = spawn(process.execPath, [file, `${built}/index.js`, url, "1", what]);
    started.push(process_);
    const lines: string[] = [];
    let errors = "";
    process_.stderr.on("data", (data) => {
      errors += data;
    });
    createInterface({ input: process_.stdout }).on("line", (line) => lines.push(line));
    const hears = async (word: string) => {
      const find = () => lines.find((line) => line.startsWith(word));
      await until(() => find() !== undefined || process_.exitCode !== null, 20_000);
      await until(() => find() !== undefined, 500).catch(() => {
        throw new Error(`it never said ${word}: ${errors.slice(-2000)}`);
      });
      return find()?.slice(word.length + 1);
    };
    return { hears, process: process_ };
  }

  test.each(["text", "tool"])("another process stops it: %s", async (what) => {
    const running = start(what);
    await running.hears(what);
    expect(await start("stop").hears("stopped")).toBe("true");
    await running.hears("ended");
    const middle = what === "text" ? ["ai"] : ["ai", "unfinished"];
    expect(JSON.parse((await start("messages").hears("messages")) as string)).toEqual(["human", ...middle, "note"]);
  });

  test("another process is refused", async () => {
    await start("tool").hears("tool");
    await start("text").hears("busy");
  });

  test("a killed process", async () => {
    const running = start("tool");
    await running.hears("tool");
    running.process.kill("SIGKILL");
    await until(() => running.process.signalCode !== null);
    expect(await start("stop").hears("stopped")).toBe("true");
    await start("carry").hears("ended");
    const saved = JSON.parse((await start("messages").hears("messages")) as string);
    expect(saved).toEqual(["human", "ai", "unfinished", "note"]);
  });
});

describe.each(KINDS)("waiting for the end, %s", (kind) => {
  let saver: BaseCheckpointSaver;
  let close: () => Promise<void>;
  beforeEach(async () => {
    ({ saver, close } = await openSaver(kind));
  });
  afterEach(() => close());

  const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  /** A node after the last model call, which doesn't know about stops. */
  const slowEnd = createMiddleware({
    name: "SlowEnd",
    afterAgent: async () => {
      await pause(150);
    },
  });
  const LONG = ai(SLOW.repeat(20));
  const waitFor = (graph: RunsGraph, runId: string, wait = 5000) => stop(graph as never, CONFIG, { runId, wait });
  const tooLate = { name: "TimeoutError" };

  /** Waits until this run is in a model or tool. */
  async function works(runId = "a") {
    for (;;) {
      const last = await new Runs(saver, "1").read();
      if (last?.working && last.runId === runId) return;
      await pause(5);
    }
  }

  /** Not even the checkpoint of the last node. */
  async function nothingComesLater<T>(graph: RunsGraph, running: Promise<T>): Promise<T> {
    const then = (await graph.getState(CONFIG)).config;
    const result = await running;
    expect((await graph.getState(CONFIG)).config).toEqual(then);
    return result;
  }

  test.for(["sync", "exit"] as const)("durability %s", async (durability) => {
    const graph = agent(saver, [LONG, ai("fine")], [], [slowEnd]);
    // The state of this one looks finished while the next one runs
    await run(agent(saver, [ai("first")]), say("0"), undefined, { runId: "0", durability });
    const running = run(graph, say(), undefined, { runId: "a", durability });
    await works();
    expect(await waitFor(graph, "a")).toBe(true);
    expect((await marks(graph)).at(-1)).toBe("note");
    await nothingComesLater(graph, running);
    await run(graph, say("next"), undefined, { runId: "b" });
    expect(problem(await messagesOf(graph))).toBeUndefined();
  });

  test("no longer than that", async () => {
    const graph = agent(saver, [LONG], [], [slowEnd]);
    const running = run(graph, say(), undefined, { runId: "a" });
    await works();
    await expect(waitFor(graph, "a", 50)).rejects.toMatchObject(tooLate);
    expect(await waitFor(graph, "a")).toBe(false); // again, and now no model works
    expect(((await nothingComesLater(graph, running)) as Stop).stopped).toBe(true);
  });

  test("of a run that hasn't begun", async () => {
    const graph = agent(saver, [LONG], [], [slowEnd]);
    const waiting = waitFor(graph, "a");
    await pause(50);
    const running = run(graph, say(), undefined, { runId: "a" });
    expect(await waiting).toBe(false);
    await nothingComesLater(graph, running);
    await expect(waitFor(graph, "never", 50)).rejects.toMatchObject(tooLate);
  });

  test("of a run that was stopped before its first call", async () => {
    const graph = agent(saver, [LONG], [], [slowEnd]);
    const control = new Stop({ runId: "a" });
    control.stop();
    const running = graph.invoke(say(), { ...CONFIG, control });
    expect(await waitFor(graph, "a")).toBe(false);
    await nothingComesLater(graph, running);
  });

  test("at an interrupt", async () => {
    const pay = makeTool("pay", async ({ n }) => `${n}: ${interrupt(n)}`);
    const graph = agent(saver, [ai("", tc("pay", { n: 1 }), tc("pay", { n: 2 }))], [pay]);
    await run(graph, say(), undefined, { runId: "a", durability: "sync" });
    expect(await waitFor(graph, "a", 1000)).toBe(false);
    const [first] = await openInterrupts(graph as never, CONFIG);
    const input = await resume(graph as never, { [first?.id as string]: "yes" }, CONFIG);
    await run(graph, input, undefined, { runId: "b", durability: "sync" });
    // the other one may as well be a tool that works again
    await expect(waitFor(graph, "b", 50)).rejects.toMatchObject(tooLate);
  });

  test("not of a failed run", async () => {
    const breaks = createMiddleware({
      name: "Breaks",
      afterAgent: async () => {
        throw new Error("it broke");
      },
    });
    const graph = agent(saver, [ai("hi")], [], [breaks]);
    await expect(run(graph, say(), undefined, { runId: "a", durability: "sync" })).rejects.toThrow("it broke");
    await expect(waitFor(graph, "a", 50)).rejects.toMatchObject(tooLate);
  });
});
