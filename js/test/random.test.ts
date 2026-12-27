/**
 * Whole conversations with everything at random: parallel tools, decisions, old decisions, stops, planned shutdowns and
 * dying workers. Each run has settings of its own, also in the same thread.
 *
 * A failure prints the seed and what happened. STOPPABLE_CONVERSATIONS=2000 makes it a long run, and STOPPABLE_SEED
 * another one.
 */

import { AsyncLocalStorage, createHook } from "node:async_hooks";
import { setTimeout as sleep } from "node:timers/promises";
import { BaseCallbackHandler } from "@langchain/core/callbacks/base";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import type { ChatGenerationChunk } from "@langchain/core/outputs";
import { GraphDrained, type MemorySaver } from "@langchain/langgraph";
import {
  carryOn,
  type JsonValue,
  NotWaiting,
  type OpenInterrupt,
  openInterrupts,
  resume,
  SharedTask,
  Stop,
  stop as stopThread,
} from "langgraph-stoppable";
import { beforeAll, describe, expect, test, vi } from "vitest";
import { here, times, UNSURE, WAS_STOPPED } from "../src/shared.js";
import { problem, type Scripted, show } from "./fakes.js";
import type { Runs } from "./helpers.js";
import { Random } from "./random.js";
import { Shallow } from "./savers.js";
import { ASKING, SHAPES, type Shape, World } from "./world.js";

const CONVERSATIONS = Number(process.env.STOPPABLE_CONVERSATIONS ?? 5);
const SEED = Number(process.env.STOPPABLE_SEED ?? 1);
const AT_ONCE = 6; // they mostly wait, so one process can play several
const BROKEN = "a tool broke";

/** What people saw on the screen. */
class Ears extends BaseCallbackHandler {
  name = "ears";
  override awaitHandlers = true;
  readonly said = new Map<string, string>();

  override handleLLMNewToken(
    ...[, , runId, , , fields]: Parameters<NonNullable<BaseCallbackHandler["handleLLMNewToken"]>>
  ) {
    const chunk = fields?.chunk as ChatGenerationChunk | undefined;
    this.said.set(runId, (this.said.get(runId) ?? "") + (chunk?.message.text ?? ""));
  }
}

/** Rings at the n-th promise that its conversation makes. That's how a stop can come at any moment. */
class Bell {
  static readonly mine = new AsyncLocalStorage<Bell>();
  static readonly hook = createHook({
    init: (_id, type) => {
      if (type === "PROMISE") Bell.mine.getStore()?.count();
    },
  });

  #left = 0;
  #at = 0;
  #ring: (() => void) | undefined;

  /** `turn.usual` is how many promises the last whole turn made, of any conversation in the test. */
  constructor(readonly turn: { usual: number }) {}

  count() {
    if (--this.#left === 0 && this.#ring) queueMicrotask(this.#ring);
  }

  set(at: number, ring: () => void) {
    this.#left = this.#at = at;
    this.#ring = ring;
  }

  clear() {
    if (this.#left > 0) this.turn.usual = this.#at - this.#left;
    this.#ring = undefined;
  }
}

/** The storage of one worker. A dead one saves nothing more. */
class Worker extends Shallow {
  dead = false;

  constructor(inner: Shallow) {
    super(inner.shallow);
    this.storage = inner.storage;
    this.writes = inner.writes;
  }

  override async put(...args: Parameters<MemorySaver["put"]>) {
    return this.dead ? args[0] : super.put(...args);
  }

  override async putWrites(...args: Parameters<MemorySaver["putWrites"]>) {
    if (!this.dead) await super.putWrites(...args);
  }
}

type Stats = Record<string, number>;
interface Run {
  graph: Runs;
  model: Scripted;
  worker: Worker;
  last: boolean;
}

class Conversation {
  readonly trace: string[] = [];
  final: BaseMessage[] = [];
  readonly #world: World;
  readonly #config: { configurable: { thread_id: string } };
  readonly #users: string[] = [];
  readonly #shown: string[] = [];
  readonly #seen: BaseMessage[][] = [];
  readonly #unsaved: BaseMessage[][] = [];
  /** A worker died before everything was saved, so replies and calls can be gone. */
  #lossy = false;
  /** A second crash after a loss: what the first one had started. The docs ask for "sync". */
  #forgot = false;
  /** A run was shut down as planned, since the last message. */
  #drained = false;
  /** Told to stop through the checkpointer, since the last message. Or nobody could know: "exit" doesn't save the input. */
  #wasTold = false;

  constructor(
    readonly id: string,
    readonly shape: Shape,
    readonly inner: Shallow,
    readonly rnd: Random,
    readonly bell: Bell,
    readonly crashes: boolean,
    readonly stats: Stats,
  ) {
    this.#world = new World(shape, rnd);
    this.#config = { configurable: { thread_id: id } };
  }

  #count(what: string, many = 1) {
    this.stats[what] = (this.stats[what] ?? 0) + many;
  }

  async #run({ graph, model, worker, last }: Run, input: unknown) {
    const { rnd } = this;
    const runId = rnd.pick([undefined, crypto.randomUUID()]);
    const looks = rnd.next() < 0.7;
    // A stop can't reach a run without one. But it can die, and neverRerun still counts. And after a loss, only a `Stop`
    // can tell old calls from new ones. The docs ask for "sync" there
    const hasStop = !this.crashes || this.#lossy || rnd.next() < 0.8;
    const stop = new Stop({ checkEvery: looks ? 2 : null, runId });
    const abort = new AbortController();
    const ears = new Ears();
    const options = {
      streamMode: rnd.pick(["messages", "updates", ["values", "messages"]]),
      durability: rnd.pick(this.inner.shallow ? ["sync", "exit"] : ["sync", "async", "exit"]),
      subgraphs: rnd.next() < 0.5,
    };
    this.#wasTold ||= options.durability === "exit";
    const kill = this.crashes && rnd.next() < 0.6;
    const drain = hasStop && !kill && rnd.next() < 0.2;
    const remote = rnd.next() < 0.5; // another server gets the click
    const wait = remote && runId && looks && rnd.next() < 0.5 ? 300 : undefined;
    let atEnd: string | undefined; // what was saved when `stop` said that the run had ended
    let clicking: Promise<void> | undefined;
    let rang = false;
    // The last turns only count, and are never stopped.
    const at = last ? Number.MAX_SAFE_INTEGER : rnd.int(1, this.bell.turn.usual * 2);
    const how = kill ? "killed" : drain ? "told to shut down" : hasStop ? "stopped" : "left alone";
    this.trace.push(`  runs with ${JSON.stringify({ looks, hasStop, ...options })}`);
    const [beganAt] = JSON.parse(await this.#snapshot(graph));
    this.bell.set(at, () => {
      rang = true;
      if (drain) return stop.requestDrain();
      if (!kill && !hasStop) return;
      if (!kill && remote) {
        this.#wasTold = true;
        const clicked = performance.now();
        clicking = stopThread(graph as never, this.#config, { runId, wait }).then(
          async (worked) => {
            if (worked) this.#count("stopped through the checkpointer");
            else if (runId && looks) this.#count("stopped by its runId, between two calls or before the first");
            else stop.stop();
            // After that long, `stop` may only believe that the server died: a busy computer can make a run that slow
            if (!wait || performance.now() - clicked >= times.dead) return;
            this.#count("waited for the end");
            atEnd = await this.#snapshot(graph);
          },
          (error) => {
            if (!wait || error.name !== "TimeoutError") throw error;
            this.#count("not sure that it ended");
          },
        );
        return;
      }
      if (!kill) return stop.stop();
      worker.dead = true;
      abort.abort();
    });
    let error: Error | undefined;
    try {
      const config = {
        ...this.#config,
        callbacks: [ears],
        control: hasStop ? stop : undefined,
        signal: abort.signal,
        ...options,
      };
      for await (const _ of await graph.stream(input, config));
    } catch (e) {
      error = e as Error;
    }
    this.bell.clear();
    await clicking;
    if (atEnd) expect(await this.#snapshot(graph), "it hadn't ended").toBe(atEnd);
    if (rang) {
      this.trace.push(`  ${how} at ${at}`);
      this.#count(how);
    }
    if (worker.dead && this.#lossy) this.#forgot = true;
    if (worker.dead && options.durability !== "sync") {
      this.#lossy = true;
      this.#unsaved.push(...model.seen.splice(0));
    } else this.#seen.push(...model.seen.splice(0));
    if (worker.dead) return;
    this.#shown.push(...[...ears.said.values()].map((t) => t.trim()).filter((t) => t && !t.includes("INNER")));
    if (error instanceof GraphDrained) {
      this.#drained = true;
      this.#count("shut down");
      const command = await carryOn(graph, this.#config);
      const [nowAt] = JSON.parse(await this.#snapshot(graph));
      // A subagent or subgraph can be told in the middle of a step of the outer graph
      if (nowAt !== beganAt && this.shape !== "helpers" && this.shape !== "own subgraph") {
        expect(Object.keys(command?.resume ?? {}), "nothing of the next step had started").not.toContain(UNSURE);
      }
    } else if (error) {
      const all: unknown[] = error instanceof AggregateError ? error.errors : [error];
      if (!all.every((e) => String(e).includes(BROKEN))) throw error;
      this.trace.push("  a tool broke");
      this.#count("broken by a tool");
    } else if (rang && stop.stopped) {
      const state = await graph.getState(this.#config);
      const messages: BaseMessage[] = state.values.messages ?? [];
      if ((await openInterrupts(graph as never, this.#config)).length) this.#count("asked just before the stop");
      else if (messages.length) {
        expect(state.tasks, "unfinished after a stop").toEqual([]);
        expect(this.#problem(messages), "right after the stop").toBeUndefined();
        expect(messages.at(-1)?.text, "no note").toMatch(/all there is$|stopped you/);
      }
    }
  }

  async #snapshot(graph: Runs) {
    const { config, next, values } = await graph.getState(this.#config);
    return JSON.stringify([config.configurable?.checkpoint_id, next, values.messages]);
  }

  #problem = (messages: readonly BaseMessage[]) => problem(messages, this.shape !== "approval");

  async play() {
    const { rnd } = this;
    let run!: Run;
    for (let step = 0; step < 40; step++) {
      const last = step > 6;
      // Mostly the same server goes on, as long as it lives. A new one for each step would take much longer
      if (!step || run.worker.dead || rnd.next() < 0.2) {
        const worker = new Worker(this.inner);
        run = { ...this.#world.build(worker, rnd.pick([5000, 2])), worker, last };
      }
      run.last = last;
      const open = await openInterrupts<Asked>(run.graph, this.#config);
      const state = await run.graph.getState(this.#config);
      // LangGraph loses these if a new message comes instead, also without us
      const must = this.#drained && (state.next.includes("__start__") || this.shape === "own subgraph");
      const lost = (this.crashes || this.#drained) && (await carryOn(run.graph, this.#config));
      if (lost && !this.inner.shallow && !this.#wasTold) {
        expect(Object.keys(lost.resume ?? {}), "stopped by a stop for an older run").not.toContain(WAS_STOPPED);
      }
      if (lost && (last || must || rnd.next() < 0.7)) {
        // a decision, and maybe other interrupts are still open
        this.trace.push("carries on with a decision");
        this.#count("carried on");
        await this.#run(run, lost);
        continue;
      }
      if (open.length && (last || this.shape === "own subgraph" || rnd.next() < 0.75)) {
        if (await this.#resume(run, open)) continue;
      } else if (
        !open.length &&
        state.tasks.length &&
        (must || ((this.crashes || this.#drained) && rnd.next() < 0.5))
      ) {
        this.trace.push("carries on");
        this.#count("carried on");
        await this.#run(run, await carryOn(run.graph, this.#config));
        continue;
      } else if (last && this.#users.length && !state.tasks.length) break;
      if (this.#users.length > 9) throw new Error("never ends");
      const turn = `${this.id}.${this.#users.length}`;
      this.#world.plan(turn, last);
      this.trace.push(`Q${turn}${open.length ? ` while ${open.length} wait` : ""}`);
      if (open.length) this.#count("messages instead of resuming");
      this.#users.push(`Q${turn}`);
      this.#wasTold = this.#drained = false;
      await this.#run(run, { messages: [new HumanMessage({ content: `Q${turn}`, id: turn })] });
    }
    await sleep(10); // tools that were left behind
    await this.#check(run.graph);
  }

  async #resume(run: Run, open: OpenInterrupt<Asked>[]) {
    const { rnd } = this;
    let some = open;
    if (open.length > 1 && rnd.next() < 0.5) {
      some = rnd.sample(open, rnd.int(1, open.length - 1));
      this.#count("resumed some");
    }
    const yes = new Set<string>();
    const given = Object.fromEntries(some.map((q) => [q.id, this.#decide(q.value, yes)]));
    this.trace.push(`resumes ${some.length} of ${open.length}: ${[...yes].sort()}`);
    let command: Awaited<ReturnType<typeof resume>>;
    try {
      command = await resume(run.graph, given, this.#config);
    } catch (error) {
      if (!(error instanceof SharedTask && this.shape === "own toolnode")) throw error;
      this.#count("refused, shared task");
      return false;
    }
    for (const n of yes) this.#world.allowed.add(n);
    await expect(resume(run.graph, given, this.#config), "a double click").rejects.toThrow(NotWaiting);
    await this.#run(run, command);
    this.#count("resumed");
    return true;
  }

  #decide(value: Asked, yes: Set<string>): JsonValue {
    const ok = (name: string) => {
      if (this.rnd.next() >= 0.7) return false;
      yes.add(name);
      return true;
    };
    if ("n" in value) return ok(value.n + (value.first ? " first" : "")) ? "yes" : "no";
    const decisions = value.actionRequests.map(
      ({ args: { n } }): JsonValue => (ok(n) ? { type: "approve" } : { type: "reject", message: `refused ${n}` }),
    );
    return { decisions };
  }

  async #check(graph: Runs) {
    const state = await graph.getState(this.#config);
    const messages: BaseMessage[] = state.values.messages;
    this.final = messages;
    for (const request of [...this.#seen, ...this.#unsaved, messages]) expect(this.#problem(request)).toBeUndefined();
    expect(state.tasks, "unfinished at the end").toEqual([]);

    const read = (ms: BaseMessage[]) =>
      ms
        .filter((m) => m.type !== "system")
        .map((m) => [m.type, m.id, m.text, ToolMessage.isInstance(m) && m.tool_call_id].join(" | "));
    const requests = [...this.#seen, messages].map(read);
    for (const [i, before] of requests.slice(0, -1).entries()) {
      expect(requests[i + 1]?.slice(0, before.length), "changed what a model had read").toEqual(before);
    }

    const users = messages.filter((m) => m.type === "human" && m.text.startsWith("Q")).map((m) => m.text);
    expect(users, "user messages").toEqual(this.crashes ? this.#users.filter((u) => users.includes(u)) : this.#users);
    const replies = messages.filter((m) => AIMessage.isInstance(m));
    const texts = replies.map((m) => m.text.trim());
    expect(new Set(texts).size, "the same text twice").toBe(texts.length);
    expect(
      this.#shown.filter((t) => !texts.includes(t)),
      "people saw this, and the model doesn't know",
    ).toEqual([]);
    expect(texts.join(), "a subagent's words").not.toContain("INNER");

    const ids = new Map(replies.flatMap((m) => (m.tool_calls ?? []).map((c) => [c.args.n as string, c.id])));
    const results = new Map(messages.filter((m) => ToolMessage.isInstance(m)).map((m) => [m.tool_call_id, m.text]));
    for (const [n, events] of this.#world.did) {
      if (n.endsWith("pay") && events.includes("start")) {
        expect(this.#world.allowed.has(n), `paid without a yes: ${n}`).toBe(true);
      }
      if (events.includes("hold")) {
        expect(this.#world.allowed.has(`${n} first`), `held without a yes: ${n}`).toBe(true);
      }
      const starts = events.filter((event) => event === "start").length;
      if (!this.#forgot && this.#world.once.some((kind) => n.endsWith(kind)))
        expect(starts, `worked twice: ${n}`).toBeLessThan(2);
      if (!ids.has(n) && this.#lossy) continue;
      expect(ids.has(n), `the model doesn't know about ${n}`).toBe(true);
      if (starts > 1) this.#count("worked twice");
      if (events.includes("start")) {
        expect(results.get(ids.get(n) as string), `${n} happened`).toMatch(/^did|^Stopped before/);
      }
    }
    for (const [n, id] of ids) {
      const text = results.get(id as string) ?? "";
      if (text.startsWith("did"))
        expect(this.#world.did.get(n), `${n} didn't happen, but reads: ${text}`).toContain("done");
      this.#count(/^did|^refused/.test(text) ? "real results" : "stand-ins");
    }
  }
}

type Asked = { n: string; first?: boolean } | { actionRequests: { args: { n: string } }[] };

function expectedOf(shape: Shape, crashes: boolean): string[] {
  const resumed = ASKING.has(shape) && shape !== "own toolnode" ? ["resumed"] : [];
  return ["stopped", ...(crashes ? ["killed", "carried on"] : []), ...resumed];
}

async function playMany(shape: Shape, crashes: boolean, shallow: boolean) {
  const stats: Stats = {};
  const failures: string[] = [];
  const turn = { usual: 10_000 };
  const inner = new Shallow(shallow);
  // Some more if none was resumed yet, for example. Else the test wouldn't test that
  const enough = () => expectedOf(shape, crashes).every((what) => stats[what]);
  let next = 0;
  const play = async () => {
    const i = next++;
    if (i >= CONVERSATIONS && (i >= 100 || enough())) return;
    const bell = new Bell(turn);
    const rnd = new Random(SEED * 10_000 + i);
    const conversation = new Conversation(`c${i}`, shape, inner, rnd, bell, crashes, stats);
    try {
      await Bell.mine.run(bell, () => conversation.play());
    } catch (error) {
      const what = String((error as Error).stack).slice(0, 1200);
      failures.push([`#${i} ${what}`, ...conversation.trace, show(conversation.final)].join("\n"));
    }
    await play();
  };
  Bell.hook.enable();
  await Promise.all(Array.from({ length: AT_ONCE }, play));
  Bell.hook.disable();
  return { stats, failures };
}

/** As in `shared.test.ts`. */
beforeAll(() => {
  vi.spyOn(here, "set").mockReturnValue(here);
  vi.spyOn(console, "warn").mockImplementation(() => {}); // a dead worker can't save
  Object.assign(times, { beat: 20, dead: 60, poll: 2 });
});

const shapes = Object.keys(SHAPES) as Shape[];
describe.each([
  ["stops", false, false],
  ["crashes", true, false],
  ["stops, shallow", false, true],
  ["crashes, shallow", true, true],
] as const)("%s", (_, crashes, shallow) => {
  // LangGraph gives a subgraph's messages to the parent only at the end, so a crash loses them. And deepagents needs the
  // older checkpoints: without them, it loses all messages, also without us.
  test.for(shapes.filter((shape) => !(crashes && shape === "own subgraph") && !(shallow && shape === "deep")))(
    "%s",
    { timeout: 600_000 },
    async (shape) => {
      const { stats, failures } = await playMany(shape, crashes, shallow);
      process.stdout.write(
        `${shape}${shallow ? ", shallow" : ""}, ${CONVERSATIONS} conversations, seed ${SEED}: ${JSON.stringify(stats)}\n`,
      );
      const summary = `${failures.length} of ${CONVERSATIONS} failed, seed ${SEED}. First:\n${failures.slice(0, 2).join("\n\n")}`;
      expect(failures.length, summary).toBe(0);
      expect(
        expectedOf(shape, crashes).filter((what) => !stats[what]),
        "the test didn't test this",
      ).toEqual([]);
    },
  );
});
