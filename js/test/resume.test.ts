/** Resuming after an interrupt, one situation at a time. */

import { setTimeout as sleep } from "node:timers/promises";
import type { AIMessage } from "@langchain/core/messages";
import type { RunnableConfig } from "@langchain/core/runnables";
import { type StructuredToolInterface, tool } from "@langchain/core/tools";
import {
  type BaseCheckpointSaver,
  Command,
  END,
  interrupt,
  MemorySaver,
  MessagesAnnotation,
  Send,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { createAgent, humanInTheLoopMiddleware } from "langchain";
import {
  carryOn,
  DEFAULT_NOTICES,
  markOf,
  NotWaiting,
  openInterrupts,
  reply,
  resume,
  SharedTask,
  Stop,
  stoppableTools,
} from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { describe, expect, test } from "vitest";
import { z } from "zod";
import { UNSURE } from "../src/shared.js";
import { ai, Scripted, tc } from "./fakes.js";
import { CONFIG, messagesOf, type Runs, say } from "./helpers.js";
import { ownGraph } from "./world.js";

type Make = (model: Scripted, tools: StructuredToolInterface[], saver: BaseCheckpointSaver) => unknown;

/** A dead worker saves nothing more. LangGraph would still save the decision if a tool only failed. */
class Mortal extends MemorySaver {
  dead = false;

  override async putWrites(...args: Parameters<MemorySaver["putWrites"]>) {
    if (!this.dead) await super.putWrites(...args);
  }
}

function bank(names: string[], { saver = new MemorySaver(), make, crash = [] }: Options = {}) {
  const paid: string[] = [];
  const pay = tool(
    async ({ n }) => {
      if (interrupt(`pay ${n}?`) !== "yes") return `refused ${n}`;
      if (crash.includes(n)) {
        crash.splice(crash.indexOf(n), 1);
        (saver as Mortal).dead = true;
        throw new Error("crash");
      }
      if (n === "two interrupts" && interrupt("really?") !== "yes") return "refused after all";
      paid.push(n);
      return `paid ${n}`;
    },
    { name: "pay", schema: z.object({ n: z.string() }) },
  );
  const model = new Scripted({ turns: [ai("look", ...names.map((n) => tc("pay", { n }))), ai("fine")] });
  const middleware = [stoppableMiddleware({ checkpointer: saver })];
  const graph = make
    ? make(model, [pay], saver)
    : createAgent({ model, tools: [pay], middleware, checkpointer: saver });
  return { paid, graph: graph as Runs };
}
type Options = { saver?: MemorySaver; make?: Make; crash?: string[] };

async function ask(graph: Runs): Promise<Record<string, string>> {
  await graph.invoke(say(), { ...CONFIG, control: new Stop() });
  return Object.fromEntries((await openInterrupts(graph, CONFIG)).map((q) => [q.value, q.id]));
}

const go = (graph: Runs, command: Command | null) => graph.invoke(command, { ...CONFIG, control: new Stop() });
const open = async (graph: Runs) => (await openInterrupts(graph, CONFIG)).map((q) => q.value);
const results = async (graph: Runs) => (await messagesOf(graph)).filter((m) => m.type === "tool").map((m) => m.text);

test("one by one", async () => {
  const { paid, graph } = bank(["a", "b", "c"]);
  const ids = await ask(graph);
  await go(graph, await resume(graph, { [ids["pay b?"]!]: "yes" }, CONFIG));
  expect(paid).toEqual(["b"]);
  expect(await open(graph)).toEqual(["pay a?", "pay c?"]);
  await go(graph, await resume(graph, { [ids["pay a?"]!]: "no", [ids["pay c?"]!]: "yes" }, CONFIG));
  expect(paid).toEqual(["b", "c"]);
  expect(await open(graph)).toEqual([]);
});

/** What the model reads for each call after a new message: the mark, or the real result. */
async function afterANewMessage(graph: Runs): Promise<string[]> {
  await graph.invoke(say("something else"), { ...CONFIG, control: new Stop() });
  return (await messagesOf(graph)).filter((m) => m.type === "tool").map((m) => markOf(m) ?? m.text);
}

describe("a new message", () => {
  const asksFirst = (model: Scripted, tools: StructuredToolInterface[], checkpointer: MemorySaver) => {
    const middleware = [
      humanInTheLoopMiddleware({ interruptOn: { pay: true } }),
      stoppableMiddleware({ checkpointer }),
    ];
    return createAgent({ model, tools, middleware, checkpointer }) as unknown as Runs;
  };
  const schema = z.object({});

  test("while a tool waits", async () => {
    const { paid, graph } = bank(["a", "b", "c"]);
    const ids = await ask(graph);
    await go(graph, await resume(graph, { [ids["pay b?"]!]: "yes" }, CONFIG));
    expect(await afterANewMessage(graph)).toEqual(["waiting", "paid b", "waiting"]);
    expect(paid).toEqual(["b"]);
  });

  // In a shared task, nobody knows what the tools beside it did
  test.each([
    ["own send", "waiting"],
    ["own toolnode", "unfinished"],
  ] as const)("while a tool of a custom graph waits: %s", async (shape, mark) => {
    const { graph } = bank(["a", "b"], { make: (model, tools, saver) => ownGraph(shape, model, tools, saver, 5000) });
    await ask(graph);
    expect(await afterANewMessage(graph)).toEqual([mark, mark]);
  });

  test("while middleware waits", async () => {
    const pay = tool(() => expect.unreachable("nobody approved this"), { name: "pay", schema });
    const look = tool(() => "seen", { name: "look", schema });
    const model = new Scripted({ turns: [ai("", tc("pay"), tc("look"), tc("pay")), ai("fine")] });
    const graph = asksFirst(model, [pay, look], new MemorySaver());
    await graph.invoke(say(), CONFIG);
    // LangChain doesn't ask about "look", so nothing says that this one waited
    expect(await afterANewMessage(graph)).toEqual(["waiting", "unfinished", "waiting"]);
  });

  // It may have paid, so "it was waiting for approval" would make the model pay again
  describe.each([true, false])("after a crash of an approved tool, with a Stop: %s", (stop) => {
    const all = ["sync", "async"].flatMap((d) => ["resume", "by id", "plain"].map((how) => [how, d]));
    all.push(["resume", "exit"]); // LangGraph itself forgets what it was given with "exit" if the run dies
    test.each(all)("%s, %s", async (how, durability) => {
      const saver = new Mortal();
      const { graph } = bank(["a"], { saver, crash: ["a"] });
      const id = (await ask(graph))["pay a?"]!;
      const command =
        how === "resume"
          ? await resume(graph, { [id]: "yes" }, CONFIG)
          : new Command({ resume: how === "plain" ? "yes" : { [id]: "yes" } });
      const config = { ...CONFIG, durability, ...(stop && { control: new Stop() }) } as RunnableConfig;
      await expect(graph.invoke(command, config)).rejects.toThrow("crash");
      saver.dead = false;
      expect(await afterANewMessage(graph)).toEqual(["unfinished"]);
    });
  });

  // The subagent may have done something before it asked
  describe.each(["agent", "own toolnode"] as const)("while a subagent waits, in %s", (shape) => {
    test.each(["tool", "middleware"])("asked by its %s", async (how) => {
      const paid: string[] = [];
      const pay = tool(() => String(paid.push("first")), { name: "pay", schema });
      const work = () => (how === "tool" ? (interrupt("more?") as string) : "helped");
      const helper = tool(work, { name: "helper", schema });
      const inner = new Scripted({ turns: [ai("", tc("pay")), ai("", tc("helper")), ai("done")] });
      const asks = how === "middleware" ? [humanInTheLoopMiddleware({ interruptOn: { helper: true } })] : [];
      const subagent = createAgent({ model: inner, tools: [pay, helper], middleware: asks });
      const delegate = tool(
        async () => {
          await subagent.invoke(say());
          return "done";
        },
        { name: "helper", schema },
      );
      const checkpointer = new MemorySaver();
      const model = new Scripted({ turns: [ai("", tc("helper")), ai("fine")] });
      const middleware = [stoppableMiddleware({ checkpointer })];
      const graph =
        shape === "agent"
          ? (createAgent({ model, tools: [delegate], middleware, checkpointer }) as unknown as Runs)
          : (ownGraph(shape, model, [delegate], checkpointer, 5000) as unknown as Runs);
      await graph.invoke(say(), { ...CONFIG, control: new Stop() });
      expect(await openInterrupts(graph, CONFIG)).toHaveLength(1);
      expect(paid).toEqual(["first"]);
      expect(await afterANewMessage(graph)).toEqual(["unfinished"]);
    });
  });

  test.each([[null], ["pay"], [[null, {}, { name: null }, { name: ["pay"] }]]])(
    "after an interrupt that only looks like one of middleware: %j",
    async (actionRequests) => {
      const pay = tool(() => interrupt({ actionRequests }) as string, { name: "pay", schema });
      const model = new Scripted({ turns: [ai("", tc("pay")), ai("fine")] });
      const graph = ownGraph("own toolnode", model, [pay], new MemorySaver(), 5000) as unknown as Runs;
      await graph.invoke(say(), CONFIG);
      expect(await afterANewMessage(graph)).toEqual(["unfinished"]);
    },
  );

  // Without this package's wrapper. LangGraph.js saves by itself that somebody approved a tool
  test.each([true, false])("after a tool that nobody watched was approved, and crashed: %s", async (crashes) => {
    const saver = new Mortal();
    const work = () => {
      interrupt("pay?");
      saver.dead = true;
      throw new Error("crash");
    };
    const model = new Scripted({ turns: [ai("", tc("pay")), ai("fine")] });
    const graph = new StateGraph(MessagesAnnotation)
      .addNode("llm", async ({ messages }) => ({
        messages: await reply((m, c) => model.invoke(m, c), messages, { checkpointer: saver }),
      }))
      .addNode("work", work)
      .addEdge(START, "llm")
      .addConditionalEdges(
        "llm",
        ({ messages }) => {
          const calls = (messages.at(-1) as AIMessage).tool_calls ?? [];
          return calls.length ? calls.map((call) => new Send("work", call)) : END;
        },
        ["work", END],
      )
      .compile({ checkpointer: saver }) as unknown as Runs;
    await graph.invoke(say(), CONFIG);
    const [question] = await openInterrupts(graph, CONFIG);
    if (crashes) {
      const yes = new Command({ resume: { [question!.id]: "yes" } });
      await expect(graph.invoke(yes, CONFIG)).rejects.toThrow("crash");
      saver.dead = false;
    }
    expect(await afterANewMessage(graph)).toEqual([crashes ? "unfinished" : "waiting"]);
  });

  test("after a tool of a shared task asked like middleware", async () => {
    const paid: string[] = [];
    const work = async ({ n }: { n: string }) => {
      if (n === "a") return String(paid.push(n));
      await sleep(20); // until the other one has paid
      return interrupt({ actionRequests: [{ name: "pay" }] }) as string;
    };
    const pay = tool(work, { name: "pay", schema: z.object({ n: z.string() }) });
    const model = new Scripted({ turns: [ai("", tc("pay", { n: "a" }), tc("pay", { n: "b" })), ai("fine")] });
    const graph = ownGraph("own toolnode", model, [pay], new MemorySaver(), 5000) as unknown as Runs;
    await graph.invoke(say(), CONFIG);
    expect(paid).toEqual(["a"]);
    expect(await afterANewMessage(graph)).toEqual(["unfinished", "unfinished"]);
  });

  // The interrupt is of the other node, so it says nothing about the tool
  test.each(["the call", "the conversation"])("while a node beside a crashed tool waits, sent %s", async (sent) => {
    const saver = new Mortal();
    const model = new Scripted({ turns: [ai("", tc("pay")), ai("fine")] });
    const graph = new StateGraph(MessagesAnnotation)
      .addNode("llm", async (state) => ({
        messages: await reply((messages, config) => model.invoke(messages, config), state.messages, {
          checkpointer: saver,
        }),
      }))
      .addNode("gate", () => interrupt("go on?") as Record<string, never>)
      .addNode("work", async () => {
        await sleep(50); // until the interrupt is saved
        saver.dead = true;
        throw new Error("crash");
      })
      .addEdge(START, "llm")
      .addConditionalEdges(
        "llm",
        (state) => {
          const calls = (state.messages.at(-1) as AIMessage).tool_calls ?? [];
          const send = calls.map((c) => new Send("work", sent === "the call" ? { ...state, lg_tool_call: c } : state));
          return calls.length ? ["gate", ...send] : END;
        },
        ["gate", "work", END],
      )
      .compile({ checkpointer: saver }) as unknown as Runs;
    await expect(graph.invoke(say(), CONFIG)).rejects.toThrow("crash");
    saver.dead = false;
    expect(await afterANewMessage(graph)).toEqual(["unfinished"]);
  });

  test("after a decision whose run never showed up: nobody knows how far it got", async () => {
    const { graph } = bank(["a", "b"]);
    const ids = await ask(graph);
    await resume(graph, { [ids["pay a?"]!]: "yes" }, CONFIG);
    expect(await afterANewMessage(graph)).toEqual(["unfinished", "unfinished"]);
  });

  test("after a crash of a tool that middleware approved", async () => {
    const saver = new Mortal();
    const work = () => {
      saver.dead = true;
      throw new Error("crash");
    };
    const pay = tool(work, { name: "pay", schema });
    const graph = asksFirst(new Scripted({ turns: [ai("", tc("pay")), ai("fine")] }), [pay], saver);
    await graph.invoke(say(), CONFIG);
    const yes = new Command({ resume: { decisions: [{ type: "approve" }] } });
    await expect(graph.invoke(yes, CONFIG)).rejects.toThrow("crash");
    saver.dead = false;
    expect(await afterANewMessage(graph)).toEqual(["unfinished"]);
  });

  test("at the second interrupt of a tool, which may have done something after the first yes", async () => {
    const { graph } = bank(["two interrupts"]);
    const id = Object.values(await ask(graph))[0]!;
    await go(graph, await resume(graph, { [id]: "yes" }, CONFIG));
    expect(await afterANewMessage(graph)).toEqual(["unfinished"]);
  });

  test("while a tool waits beside one that crashed: nothing says which of the two waits", async () => {
    const saver = new Mortal();
    const work = async ({ n }: { n: string }) => {
      if (n === "a") interrupt("pay a?");
      await sleep(50); // until the interrupt is saved
      saver.dead = true;
      throw new Error("crash");
    };
    const pay = tool(work, { name: "pay", schema: z.object({ n: z.string() }) });
    const model = new Scripted({ turns: [ai("", tc("pay", { n: "a" }), tc("pay", { n: "b" })), ai("fine")] });
    const middleware = [stoppableMiddleware({ checkpointer: saver })];
    const graph = createAgent({ model, tools: [pay], middleware, checkpointer: saver }) as unknown as Runs;
    await expect(graph.invoke(say(), CONFIG)).rejects.toThrow("crash");
    saver.dead = false;
    expect(await afterANewMessage(graph)).toEqual(["unfinished", "unfinished"]);
  });
});

test("old and double decisions", async () => {
  const { paid, graph } = bank(["a", "b"]);
  const ids = await ask(graph);
  const a = ids["pay a?"]!;
  const command = await resume(graph, { [a]: "yes" }, CONFIG);
  // a double click, before the graph even runs
  const error = await resume(graph, { [a]: "yes" }, CONFIG).catch((e) => e);
  expect(error).toBeInstanceOf(NotWaiting);
  expect(error.ids).toEqual(new Set([a]));
  await go(graph, command);
  for (const wrong of [{ [a]: "yes" }, { "made up": "yes" }, {}] as Record<string, string>[]) {
    await expect(resume(graph, wrong, CONFIG)).rejects.toThrow(NotWaiting);
  }
  await graph.invoke(say("never mind"), { ...CONFIG, control: new Stop() });
  await expect(resume(graph, { [ids["pay b?"]!]: "yes" }, CONFIG)).rejects.toThrow(NotWaiting);
  expect(paid).toEqual(["a"]);
  expect(await results(graph)).toEqual(["paid a", DEFAULT_NOTICES.waiting]);
});

test("refuses a shared task", async () => {
  const make: Make = (model, tools, saver) => ownGraph("own toolnode", model, tools, saver, 5000);
  const { graph } = bank(["a", "b"], { make });
  const [id] = Object.values(await ask(graph)) as [string];
  await expect(resume(graph, { [id]: "yes" }, CONFIG)).rejects.toThrow(SharedTask);
  expect(await open(graph), "a refused `resume` must not count").not.toEqual([]);
  await resume(graph, { [id]: "yes" }, CONFIG, { allowSharedTask: true });

  const alone = bank(["a"], { make });
  const [its] = Object.values(await ask(alone.graph)) as [string];
  await go(alone.graph, await resume(alone.graph, { [its]: "yes" }, CONFIG));
  expect(alone.paid).toEqual(["a"]);
});

test("refuses a shared task in an agent of version v1", async () => {
  const make: Make = (model, tools, checkpointer) => createAgent({ model, tools, checkpointer, version: "v1" });
  const { graph } = bank(["a", "b"], { make });
  const [id] = Object.values(await ask(graph)) as [string];
  await expect(resume(graph, { [id]: "yes" }, CONFIG)).rejects.toThrow(SharedTask);
});

test("one task per call is fine, also in a subgraph", async () => {
  const make: Make = (model, tools, saver) => ownGraph("own subgraph", model, tools, saver, 5000);
  const { paid, graph } = bank(["a", "b"], { make });
  const ids = await ask(graph);
  await go(graph, await resume(graph, { [ids["pay b?"]!]: "yes" }, CONFIG));
  expect(paid).toEqual(["b"]);
});

test("a crash after the decision", async () => {
  const saver = new Mortal();
  const { paid, graph } = bank(["a"], { saver, crash: ["a"] });
  const [id] = Object.values(await ask(graph)) as [string];
  await expect(go(graph, await resume(graph, { [id]: "yes" }, CONFIG))).rejects.toThrow("crash");
  saver.dead = false;
  const state = await graph.getState(CONFIG);
  expect(state.tasks[0]?.interrupts, "LangGraph itself asks again. If not, we may not be needed").toHaveLength(1);
  expect(await open(graph), "it was resumed already").toEqual([]);
  await expect(resume(graph, { [id]: "no" }, CONFIG)).rejects.toThrow(NotWaiting);
  await go(graph, await carryOn(graph, CONFIG));
  expect(paid).toEqual(["a"]);
});

/** The last save of a dead worker lands while the next one is already looking. */
class LateSaver extends MemorySaver {
  held: Parameters<MemorySaver["putWrites"]> | undefined;
  reads = 0;

  override async putWrites(...args: Parameters<MemorySaver["putWrites"]>) {
    if (args[1].some(([channel]) => channel === "__resume__")) {
      this.held = args;
      this.reads = 0;
    } else await super.putWrites(...args);
  }

  override async getTuple(config: RunnableConfig) {
    const found = await super.getTuple(config);
    this.reads += 1;
    if (this.held && this.reads === 2) await super.putWrites(...this.held);
    return found;
  }
}

test("a yes never counts for the next interrupt", async () => {
  const saver = new LateSaver();
  const { paid, graph } = bank(["two interrupts"], { saver });
  const [id] = Object.values(await ask(graph)) as [string];
  await go(graph, await resume(graph, { [id]: "yes" }, CONFIG));
  expect(saver.held, "LangGraph saves the first decision together with the second interrupt").toBeDefined();
  saver.reads = 0;
  const command = await carryOn(graph, CONFIG);
  expect(saver.reads).toBeGreaterThanOrEqual(2);
  await go(graph, command);
  expect(paid).toEqual([]);
  expect(await open(graph)).toEqual(["really?"]);
});

test("two interrupts, one after the other", async () => {
  const { paid, graph } = bank(["two interrupts"]);
  const [first] = Object.values(await ask(graph)) as [string];
  await go(graph, await resume(graph, { [first]: "yes" }, CONFIG));
  const [second] = await openInterrupts(graph, CONFIG);
  expect(second?.value).toBe("really?");
  await expect(resume(graph, { [first]: "yes" }, CONFIG)).rejects.toThrow(NotWaiting);
  await go(graph, await resume(graph, { [second!.id]: "yes" }, CONFIG));
  expect(paid).toEqual(["two interrupts"]);
});

test("a lost decision beside an open interrupt", async () => {
  const saver = new Mortal();
  const { paid, graph } = bank(["a", "b"], { saver, crash: ["a"] });
  const ids = await ask(graph);
  await expect(go(graph, await resume(graph, { [ids["pay a?"]!]: "yes" }, CONFIG))).rejects.toThrow("crash");
  saver.dead = false;
  expect(await open(graph)).toEqual(["pay b?"]);
  await go(graph, await carryOn(graph, CONFIG));
  expect(paid).toEqual(["a"]);
  expect(await open(graph)).toEqual(["pay b?"]);
  await go(graph, await resume(graph, { [ids["pay b?"]!]: "no" }, CONFIG));
  expect(paid).toEqual(["a"]);
  expect(await open(graph)).toEqual([]);
});

test("a stop while a resumed interrupt is asked again", async () => {
  // The tool may have paid before the crash, so "it was waiting for approval" would be wrong.
  const saver = new Mortal();
  const stop = new Stop();
  const paid: string[] = [];
  const pay = tool(
    async ({ n }) => {
      if (n === "b" && paid.length) {
        await sleep(20); // until "a" has asked again, and "c" too
        stop.stop();
        await sleep(20);
      }
      if (interrupt(`pay ${n}?`) !== "yes") return "refused";
      paid.push(n);
      saver.dead = true;
      throw new Error("crash");
    },
    { name: "pay", schema: z.object({ n: z.string() }) },
  );
  const make: Make = (model, _, checkpointer) =>
    createAgent({ model, tools: [pay], middleware: [stoppableMiddleware({ checkpointer })], checkpointer });
  const { graph } = bank(["a", "b", "c"], { saver, make });
  const ids = await ask(graph);
  await expect(go(graph, await resume(graph, { [ids["pay a?"]!]: "yes" }, CONFIG))).rejects.toThrow("crash");
  saver.dead = false;
  await graph.invoke(await resume(graph, { [ids["pay b?"]!]: "yes" }, CONFIG), { ...CONFIG, control: stop });
  const { unfinished, waiting } = DEFAULT_NOTICES;
  expect(paid).toEqual(["a"]);
  expect(await results(graph)).toEqual([unfinished, unfinished, waiting]);
});

test("a decision never runs the tool of another one", async () => {
  // The first may still be running. `resume` can't tell that from a crash.
  const { graph } = bank(["a", "b"]);
  const ids = await ask(graph);
  await resume(graph, { [ids["pay a?"]!]: "yes" }, CONFIG);
  const command = await resume(graph, { [ids["pay b?"]!]: "yes" }, CONFIG);
  const { [UNSURE]: unsure, ...values } = command.resume as Record<string, unknown>;
  expect(unsure).toHaveLength(1);
  expect({ ...values }).toEqual({ [ids["pay b?"]!]: "yes" });
});

/** Like a database: others get a turn while it works. */
class SlowSaver extends MemorySaver {
  override async getTuple(config: RunnableConfig) {
    await sleep(2);
    return super.getTuple(config);
  }
}

test("clicks at the same moment", async () => {
  // Only one counts. The other would resume the next interrupt of the tool, which nobody has seen.
  for (let i = 0; i < 10; i++) {
    const { paid, graph } = bank(["two interrupts", "b"], { saver: new SlowSaver() });
    const ids = await ask(graph);
    const first = ids["pay two interrupts?"] as string;
    const all = Object.fromEntries(Object.values(ids).map((id) => [id, "yes"]));
    const clicks = [all, all, { [first]: "yes" }, { [first]: "yes" }].map((a) => resume(graph, a, CONFIG));
    const done = await Promise.allSettled(clicks);
    const commands = done.flatMap((d) => (d.status === "fulfilled" ? [d.value] : []));
    for (const d of done) if (d.status === "rejected") expect(d.reason).toBeInstanceOf(NotWaiting);
    expect(commands.filter((c) => first in (c.resume as object))).toHaveLength(1);
    for (const command of commands) await go(graph, command);
    expect(paid).not.toContain("two interrupts");
    expect(await open(graph)).toContain("really?");
  }
});

describe("a graph called in a node", () => {
  // `resume` can't look into the inner graph here. The docs say what makes it safe.
  const agent: Make = (model, tools) => createAgent({ model, tools, middleware: [stoppableMiddleware()] });
  const send: Make = (model, tools, saver) => ownGraph("own send", model, tools, saver, 5000);
  test.each([
    ["createAgent", agent, "a"],
    ["createAgent", agent, "b"],
    ["Send", send, "a"],
    ["Send", send, "b"],
  ] as const)("%s, yes only to %s", async (_, make, wanted) => {
    // The order of the interrupts changes from run to run, and the yes still goes to the right one.
    const paid: string[] = [];
    const asked: string[] = [];
    const pay = tool(
      async ({ n }) => {
        const firstTime = !asked.includes(n);
        asked.push(n);
        await sleep((n === "b") === firstTime ? 40 : 0);
        if (interrupt(`pay ${n}?`) !== "yes") return "refused";
        paid.push(n);
        return "paid";
      },
      { name: "pay", schema: z.object({ n: z.string() }) },
    );
    const { graph } = bank(["a", "b"], {
      make: (model, _tools, checkpointer) => {
        const inner = make(model, [pay], undefined as never) as Runs;
        return new StateGraph(MessagesAnnotation)
          .addNode("call", async (state) => (await inner.invoke(state)) as typeof state)
          .addEdge(START, "call")
          .compile({ checkpointer });
      },
    });
    await graph.invoke(say(), { ...CONFIG, control: new Stop() });
    for (
      let waiting = await openInterrupts(graph, CONFIG);
      waiting.length;
      waiting = await openInterrupts(graph, CONFIG)
    ) {
      const given = waiting.map((q) => [q.id, q.value === `pay ${wanted}?` ? "yes" : "no"]);
      await go(graph, await resume(graph, Object.fromEntries(given), CONFIG));
    }
    expect(paid).toEqual([wanted]);
  });
});

test("refuses a shared task that came with `Send`", async () => {
  const make: Make = (model, tools, checkpointer) =>
    new StateGraph(MessagesAnnotation)
      .addNode("llm", async ({ messages }) => ({ messages: await reply((m, c) => model.invoke(m, c), messages) }))
      .addNode("tools", new ToolNode(stoppableTools(tools)))
      .addEdge(START, "llm")
      .addEdge("tools", "llm")
      .addConditionalEdges(
        "llm",
        (state) => {
          const calls = (state.messages.at(-1) as AIMessage).tool_calls;
          if (!calls?.length) return END;
          return [new Send("tools", state)];
        },
        ["tools", END],
      )
      .compile({ checkpointer });
  const two = bank(["a", "b"], { make });
  const [id] = Object.values(await ask(two.graph)) as [string];
  await expect(resume(two.graph, { [id]: "yes" }, CONFIG)).rejects.toThrow(SharedTask);
  const alone = bank(["a"], { make });
  const [its] = Object.values(await ask(alone.graph)) as [string];
  await go(alone.graph, await resume(alone.graph, { [its]: "yes" }, CONFIG));
  expect(alone.paid).toEqual(["a"]);
});

test("stopped before a resumed tool goes on", async () => {
  // It may have done something before it asked, so "not run" would be a lie.
  const { paid, graph } = bank(["a"]);
  const [id] = Object.values(await ask(graph)) as [string];
  const control = new Stop();
  control.stop();
  await graph.invoke(await resume(graph, { [id]: "yes" }, CONFIG), { ...CONFIG, control });
  expect(paid).toEqual([]);
  expect(await results(graph)).toEqual([DEFAULT_NOTICES.unfinished]);
});

test("nothing to carry on", async () => {
  const { graph } = bank(["a"]);
  expect(await carryOn(graph, CONFIG)).toBeNull();
  expect(await openInterrupts(graph, CONFIG)).toEqual([]);
});

test("what LangGraph does without us", async () => {
  // The reason for ids: a plain decision from an old card approves whatever is asked now. If this fails, LangGraph got
  // safer, and the docs should say so.
  const { paid, graph } = bank(["something else"]);
  await ask(graph);
  await go(graph, new Command({ resume: "yes" }));
  expect(paid).toEqual(["something else"]);
});

test("nothing to carry on with when the resumed tool is done and another one still asks", async () => {
  const { graph } = bank(["a", "b"]);
  const ids = await ask(graph);
  await go(graph, await resume(graph, { [ids["pay a?"]!]: "yes" }, CONFIG));
  expect(await open(graph)).toEqual(["pay b?"]);
  expect(await carryOn(graph, CONFIG)).toBeNull();
});
