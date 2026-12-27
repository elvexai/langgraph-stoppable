/**
 * Each combination of settings, for what one run leaves behind and the next one reads.
 *
 * A run can differ from the one before it in the same thread: another server, another version of the app, another
 * caller. So the settings of both count.
 */

import type { MemorySaver } from "@langchain/langgraph";
import { createAgent, createMiddleware, tool } from "langchain";
import { carryOn, DEFAULT_NOTICES, Stop, stop } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { afterEach, beforeEach, describe, expect, test } from "vitest";
import { z } from "zod";
import { times } from "../src/shared.js";
import { ai, Scripted, tc } from "./fakes.js";
import { CONFIG, messagesOf, type Runs, say } from "./helpers.js";
import { Shallow } from "./savers.js";

const RUNS = {
  looks: () => new Stop(),
  "doesn't look": () => new Stop({ checkEvery: null }),
  "no stop": () => undefined,
};
type How = keyof typeof RUNS;
const HOWS = Object.keys(RUNS) as How[];
const EARLIER = [undefined, ...HOWS];
const SAVERS = ["memory", "shallow"] as const;

/** A dead worker saves nothing more. */
class Mortal extends Shallow {
  dead = false;
  /** When a tool starts. */
  unreachable = false;

  override async put(...args: Parameters<MemorySaver["put"]>) {
    const [config, { id }, metadata] = args;
    if (this.unreachable && "stoppable_step" in metadata) throw new Error("no database");
    if (this.dead) return { configurable: { ...config.configurable, checkpoint_id: id } };
    return super.put(...args);
  }

  override async putWrites(...args: Parameters<MemorySaver["putWrites"]>) {
    if (!this.dead) await super.putWrites(...args);
  }
}

class Office {
  readonly sent: string[] = [];
  readonly saver: Mortal;
  readonly graph: Runs;
  /** Done once, right before the model or right before the tools. So none of them has started yet. */
  readonly before: { model?: () => void; tools?: () => void } = {};
  toolCrashes = false;
  #run = new AbortController();

  constructor(saver: (typeof SAVERS)[number]) {
    this.saver = new Mortal(saver === "shallow");
    const model = new Scripted({
      follow: (messages) => {
        const last = messages.at(-1);
        if (last?.type !== "human") return ai("fine");
        const asked = messages.filter((m) => m.type === "human" && m.text === "send").length;
        return last.text === "send" ? ai("look", tc("send", { n: String(asked) })) : ai("hello");
      },
    });
    const send = tool(
      async ({ n }) => {
        this.sent.push(n);
        if (this.toolCrashes) this.crash();
        return `sent ${n}`;
      },
      { name: "send", schema: z.object({ n: z.string() }) },
    );
    const once = (where: "model" | "tools") => {
      const does = this.before[where];
      delete this.before[where];
      does?.();
      return undefined;
    };
    const before = createMiddleware({
      name: "Before",
      beforeModel: () => once("model"),
      afterModel: () => once("tools"),
    });
    const ours = stoppableMiddleware({ checkpointer: this.saver, neverRerun: ["send"] });
    this.graph = createAgent({
      model,
      tools: [send],
      middleware: [before, ours] as const,
      checkpointer: this.saver,
    }) as unknown as Runs;
  }

  readonly crash = () => {
    this.saver.dead = true;
    this.#run.abort(new Error("crash"));
    throw new Error("crash");
  };

  async run(input: unknown, control: Stop | undefined, options: object = {}) {
    this.#run = new AbortController();
    await this.graph.invoke(input, { ...CONFIG, control, signal: this.#run.signal, ...options });
  }

  async carryOn(control: Stop | undefined) {
    this.saver.dead = this.toolCrashes = false;
    await this.run(await carryOn(this.graph, CONFIG), control);
  }

  async results() {
    return (await messagesOf(this.graph)).filter((m) => m.type === "tool").map((m) => m.text);
  }
}

const usual = { ...times };
beforeEach(() => void Object.assign(times, { beat: 20, dead: 60 }));
afterEach(() => void Object.assign(times, usual));

describe.each(SAVERS)("%s", (saver) => {
  describe.each(EARLIER)("after a run: %s", (earlier) => {
    // With the durability "sync", as the docs ask for. The other two can lose the call, which `random.test.ts` tries
    test.each(HOWS.flatMap((how) => HOWS.map((next) => [how, next] as const)))(
      "a crash in a tool that must not run twice: %s, then %s",
      async (how, next) => {
        const office = new Office(saver);
        if (earlier) await office.run(say("send"), RUNS[earlier]());
        office.toolCrashes = true;
        await expect(office.run(say("send"), RUNS[how](), { durability: "sync" })).rejects.toThrow();
        await office.carryOn(RUNS[next]());
        expect(office.sent).toEqual(earlier ? ["1", "2"] : ["1"]);
        expect((await office.results()).at(-1)).toBe(DEFAULT_NOTICES.unfinished);
      },
    );

    // Nothing had started, so the tool runs, and once
    test.each(
      (["looks", "doesn't look"] as const).flatMap((how) => ["sync", "async", "exit"].map((d) => [how, d] as const)),
    )("a planned shutdown before the tools: %s, %s", async (how, durability) => {
      const office = new Office(saver);
      if (earlier) await office.run(say("send"), RUNS[earlier]());
      const control = RUNS[how]();
      office.before.tools = () => control.requestDrain();
      await expect(office.run(say("send"), control, { durability })).rejects.toThrow();
      expect((await office.graph.getState(CONFIG)).next).toEqual(["tools"]);
      await office.carryOn(RUNS[how]());
      expect(office.sent).toEqual(earlier ? ["1", "2"] : ["1"]);
      expect((await office.results()).at(-1)).toMatch(/^sent/);
    });
  });
});

test.each(HOWS)("it does not start if that can not be saved: %s", async (how) => {
  const office = new Office("memory");
  office.before.tools = () => {
    office.saver.unreachable = true;
  };
  await expect(office.run(say("send"), RUNS[how]())).rejects.toThrow("no database");
  expect(office.sent).toEqual([]);
});

describe.each(["model", "tools"] as const)("a crash before the %s", (where) => {
  test.each(HOWS)("an old stop is not for a newer run: %s", async (how) => {
    // The run before was stopped, and this one wasn't. So it has to go on after a crash
    const office = new Office("memory");
    await office.run(say("hello"), new Stop());
    await stop(office.graph, CONFIG);
    office.before[where] = office.crash;
    await expect(office.run(say("send"), RUNS[how](), { durability: "sync" })).rejects.toThrow();
    await office.carryOn(new Stop());
    expect(office.sent).toEqual(["1"]);
    expect(await office.results()).toEqual(["sent 1"]);
  });
});
