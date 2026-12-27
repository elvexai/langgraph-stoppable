/** Tools that must not run twice, one situation at a time. The random conversations look for it at any moment. */

import { setTimeout as sleep } from "node:timers/promises";
import type { BaseMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import { type BaseCheckpointSaver, type Command, interrupt, MemorySaver } from "@langchain/langgraph";
import { type AgentMiddleware, createAgent, humanInTheLoopMiddleware, tool } from "langchain";
import { carryOn, DEFAULT_NOTICES, markOf, openInterrupts, resume, Stop, stop } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { z } from "zod";
import { times } from "../src/shared.js";
import { ai, Scripted, type Turn, tc } from "./fakes.js";
import { CONFIG, messagesOf, type Runs, say, until } from "./helpers.js";
import { ownGraph } from "./world.js";

const { unfinished } = DEFAULT_NOTICES;
const schema = z.object({ n: z.string() });

/** A dead worker saves nothing more. */
class Mortal extends MemorySaver {
  dead = false;
  /** As with `durability: "async"`, when the worker dies before the checkpoint has arrived. */
  losesReplies = false;
  /** When a tool starts. */
  unreachable = false;
  #firstStep: string | undefined;

  override async putWrites(...args: Parameters<MemorySaver["putWrites"]>) {
    if (!this.dead) await super.putWrites(...args);
  }

  override async put(...args: Parameters<MemorySaver["put"]>) {
    const [config, checkpoint, metadata] = args;
    const { stoppable_step: step, stoppable_working: working } = metadata as Record<string, unknown>;
    this.#firstStep ??= step as string | undefined;
    if (this.unreachable && working && step !== this.#firstStep) throw new Error("no database");
    const last = (checkpoint.channel_values.messages as BaseMessage[] | undefined)?.at(-1);
    const lost = this.losesReplies && last && "tool_calls" in last && (last.tool_calls as unknown[]).length;
    if (this.dead || lost) return { configurable: { ...config.configurable, checkpoint_id: checkpoint.id } };
    return super.put(...args);
  }
}

type Name = "send" | "search" | "ask";
type Make = (model: Scripted, tools: StructuredToolInterface[], saver: BaseCheckpointSaver) => unknown;
type Options = { before?: AgentMiddleware[]; dies?: Name[]; make?: Make };

/** Has a tool that must not run twice, and one that may. Each dies with the worker as often as it's told to. */
class Office {
  readonly did: string[] = [];
  readonly saver = new Mortal();
  readonly dies: Name[];
  readonly model: Scripted;
  readonly graph: Runs;
  /** A tool node of LangGraph makes a result of an error, so a crash cancels the run too. */
  #run = new AbortController();

  constructor(calls: ReturnType<typeof tc>[], { before = [], dies = ["send"], make }: Options = {}) {
    this.dies = dies;
    const work = async (name: Name, n: string) => {
      this.did.push(`${name} ${n}`);
      if (!this.dies.includes(name)) return `did ${name} ${n}`;
      this.dies.splice(this.dies.indexOf(name), 1);
      await sleep(20); // the tools beside it have started too
      this.saver.dead = true;
      this.#run.abort(new Error("crash"));
      throw new Error("crash");
    };
    const tools = [
      tool(({ n }) => work("send", n), { name: "send", schema }),
      tool(({ n }) => work("search", n), { name: "search", schema }),
      tool(async ({ n }): Promise<string> => (interrupt(`${n}?`) === "yes" ? work("ask", n) : "refused"), {
        name: "ask",
        schema,
      }),
    ];
    const turns = [ai("look", ...calls), ai("again", tc("send", { n: "later" })), ai("fine")];
    this.model = new Scripted({ turns, delay: 5 });
    const ours = stoppableMiddleware({ checkpointer: this.saver, neverRerun: ["send", "ask"] });
    this.graph = (
      make
        ? make(this.model, tools, this.saver)
        : createAgent({ model: this.model, tools, middleware: [...before, ours] as const, checkpointer: this.saver })
    ) as Runs;
  }

  async crash(input: unknown, options: object = {}) {
    this.#run = new AbortController();
    const { signal } = this.#run;
    await expect(this.graph.invoke(input, { ...CONFIG, control: new Stop(), signal, ...options })).rejects.toThrow();
    await sleep(5);
    this.saver.dead = false;
  }

  async go(input: unknown) {
    await this.graph.invoke(input, { ...CONFIG, control: new Stop() });
  }

  async carryOn(): Promise<Command | null> {
    return carryOn(this.graph, CONFIG);
  }

  async open(): Promise<Record<string, string>> {
    return Object.fromEntries((await openInterrupts(this.graph, CONFIG)).map(({ id, value }) => [value, id]));
  }

  async results() {
    return (await messagesOf(this.graph)).filter((m) => m.type === "tool");
  }

  async texts() {
    return (await this.results()).map((m) => m.text);
  }
}

const call = (name: Name, n: string) => tc(name, { n });

const usual = { ...times };
beforeEach(() => void Object.assign(times, { beat: 50, dead: 150 }));
afterEach(() => void Object.assign(times, usual));

test("only the others run again", async () => {
  const office = new Office([call("send", "1"), call("search", "2")], { dies: ["send", "search"] });
  await office.crash(say());
  office.dies.length = 0;
  await office.go(await office.carryOn());
  expect(office.did.toSorted(), "a new call runs").toEqual(["search 2", "search 2", "send 1", "send later"]);
  expect(await office.texts()).toEqual([unfinished, "did search 2", "did send later"]);
  expect((await office.results()).map(markOf)).toEqual(["unfinished", undefined, undefined]);
});

test("not after a second crash either", async () => {
  const office = new Office([call("send", "1"), call("search", "2")], { dies: ["send", "search", "search"] });
  await office.crash(say());
  await office.crash(await office.carryOn());
  office.dies.length = 0;
  await office.go(await office.carryOn());
  expect(office.did.filter((did) => did === "send 1")).toHaveLength(1);
  expect((await office.texts())[0]).toBe(unfinished);
});

test("a crash after the approval", async () => {
  const office = new Office([call("ask", "1")], { dies: ["ask"] });
  await office.go(say());
  const ids = await office.open();
  await office.crash(await resume(office.graph, { [ids["1?"]!]: "yes" }, CONFIG));
  await office.go(await office.carryOn());
  expect(office.did).toEqual(["ask 1", "send later"]);
  expect(await office.open()).toEqual({});
  expect(await office.texts()).toEqual([unfinished, "did send later"]);
});

test("an approval runs the tool", async () => {
  const office = new Office([call("ask", "1"), call("ask", "2")], { dies: [] });
  await office.go(say());
  const ids = await office.open();
  expect(await office.carryOn(), "nothing crashed").toBeNull();
  await office.go(await resume(office.graph, { [ids["1?"]!]: "yes" }, CONFIG));
  expect(await office.carryOn(), "one has finished, and the other one waits").toBeNull();
  await office.go(await resume(office.graph, { [ids["2?"]!]: "yes" }, CONFIG));
  expect(office.did).toEqual(["ask 1", "ask 2", "send later"]);
});

// The one that waits is asked about again, and runs after a yes. The other one never runs again.
test.each([true, false])("one still waits for approval beside it, carries on: %s", async (carriesOn) => {
  const office = new Office([call("ask", "1"), call("ask", "2")], { dies: ["ask"] });
  await office.go(say());
  await office.crash(await resume(office.graph, { [(await office.open())["1?"]!]: "yes" }, CONFIG));
  if (carriesOn) await office.go(await office.carryOn());
  const open = await office.open();
  expect(Object.keys(open)).toEqual(["2?"]);
  expect(office.did).toEqual(["ask 1"]);
  await office.go(await resume(office.graph, { [open["2?"]!]: "yes" }, CONFIG));
  expect(office.did).toEqual(["ask 1", "ask 2", "send later"]);
  expect(await office.texts()).toEqual([unfinished, "did ask 2", "did send later"]);
});

test("the approval middleware", async () => {
  const before = [humanInTheLoopMiddleware({ interruptOn: { send: true } }) as AgentMiddleware];
  const office = new Office([call("send", "1")], { before });
  const yes = async () => {
    const [pending] = await openInterrupts(office.graph, CONFIG);
    return resume(office.graph, { [pending!.id]: { decisions: [{ type: "approve" }] } }, CONFIG);
  };
  await office.go(say());
  await office.crash(await yes());
  await office.go(await office.carryOn());
  expect(office.did).toEqual(["send 1"]);
  await office.go(await yes()); // to the new call
  expect(office.did).toEqual(["send 1", "send later"]);
});

test("nothing to carry on if the crashed run saved nothing", async () => {
  // With "exit", the thread is back at the approval that it waited for. That's not something to go on with
  const office = new Office([call("ask", "1")]);
  await office.go(say());
  await office.crash(say(), { durability: "exit" });
  expect(office.did).toEqual(["send later"]);
  expect(await office.carryOn()).toBeNull();
  const { "1?": pending } = await office.open();
  await office.go(await resume(office.graph, { [pending as string]: "yes" }, CONFIG));
  expect((await office.texts())[0]).toBe("did ask 1");
});

test("a stop does not count for a later approval", async () => {
  // The run that saved itself last has died. The one that asks doesn't look for stops, so nothing of it is saved
  const asks = humanInTheLoopMiddleware({ interruptOn: { search: true } }) as AgentMiddleware;
  const office = new Office([call("send", "1")], { before: [asks] });
  (office.model.fields.turns as Turn[])[1] = ai("again", call("search", "2"));
  await office.crash(say());
  await office.graph.invoke(await office.carryOn(), { ...CONFIG, control: new Stop({ checkEvery: null }) });
  await stop(office.graph, CONFIG);
  expect(await office.carryOn()).toBeNull();
  const [pending] = await openInterrupts(office.graph, CONFIG);
  const yes = { decisions: [{ type: "approve" }] };
  await office.go(await resume(office.graph, { [pending?.id as string]: yes }, CONFIG));
  expect(office.did).toEqual(["send 1", "search 2"]);
});

test("after a planned shutdown it runs", async () => {
  // No tool had started, so nothing is unsure
  const office = new Office([call("send", "1")], { dies: [] });
  const stop = new Stop();
  const run = office.graph.invoke(say(), { ...CONFIG, control: stop }).catch((error) => error);
  await until(() => office.model.seen.length > 0);
  stop.requestDrain();
  await run;
  expect(office.did).toEqual([]);
  await office.go(await office.carryOn());
  expect(office.did).toEqual(["send 1", "send later"]);
});

test("the last checkpoint did not arrive", async () => {
  // LangGraph then starts a new step for the tool, and doesn't know that it worked before
  const office = new Office([call("send", "1")]);
  office.saver.losesReplies = true;
  await office.crash(say(), { durability: "async" });
  office.saver.losesReplies = false;
  await office.go(await office.carryOn());
  expect(office.did).toEqual(["send 1", "send later"]);
  expect(await office.texts()).toEqual([unfinished, "did send later"]);
});

test("doesn't start if that can't be saved", async () => {
  // Else nobody would know after a crash that it had started. The other tools do start
  const office = new Office([call("send", "1"), call("search", "2")], { dies: [] });
  office.saver.unreachable = true;
  await expect(office.go(say())).rejects.toThrow("no database");
  expect(office.did).not.toContain("send 1");
  office.saver.unreachable = false;
  await office.go(await office.carryOn());
  expect(office.did, "by now, nobody can be sure").not.toContain("send 1");
  expect(await office.texts()).toEqual([unfinished, "did search 2", "did send later"]);
});

test("own graph", async () => {
  // There all calls of a reply share a task, so all of them would run again
  const make: Make = (model, tools, saver) => ownGraph("own toolnode", model, tools, saver, 5000, ["send"]);
  const office = new Office([call("send", "1"), call("search", "2")], { make });
  await office.crash(say());
  await office.go(await office.carryOn());
  expect(office.did.toSorted()).toEqual(["search 2", "search 2", "send 1", "send later"]);
});

describe("a tool of a subagent", () => {
  test.each(["outside", "inside"])("listed %s", async (listed) => {
    const saver = new Mortal();
    const sent: string[] = [];
    const send = tool(
      async ({ n }) => {
        if (interrupt("send?") !== "yes") return "refused";
        sent.push(n);
        if (sent.length > 1) return "sent";
        saver.dead = true;
        throw new Error("crash");
      },
      { name: "send", schema },
    );
    const follow = (messages: BaseMessage[]) =>
      messages.at(-1)?.type === "tool" ? ai("INNER done") : ai("INNER", tc("send", { n: "1" }));
    const helper = tool(
      async () => {
        const inner = stoppableMiddleware({ neverRerun: listed === "inside" ? ["send"] : [] });
        const agent = createAgent({ model: new Scripted({ follow }), tools: [send], middleware: [inner] });
        return (await agent.invoke(say("go") as never)).messages.at(-1)?.text ?? "";
      },
      { name: "helper", schema },
    );
    const ours = stoppableMiddleware({ checkpointer: saver, neverRerun: listed === "outside" ? ["helper"] : [] });
    const model = new Scripted({ turns: [ai("look", tc("helper", { n: "1" })), ai("fine")] });
    const graph = createAgent({
      model,
      tools: [helper],
      middleware: [ours],
      checkpointer: saver,
    }) as unknown as Runs;
    const go = (input: unknown) => graph.invoke(input, { ...CONFIG, control: new Stop() });
    await go(say());
    const [pending] = await openInterrupts(graph, CONFIG);
    await expect(go(await resume(graph, { [pending!.id]: "yes" }, CONFIG))).rejects.toThrow("crash");
    saver.dead = false;
    await go(await carryOn(graph, CONFIG));
    expect(sent).toEqual(["1"]);
    const [result] = (await messagesOf(graph)).filter((m) => m.type === "tool");
    expect(result?.text).toBe(listed === "outside" ? unfinished : "INNER done");
  });
});
