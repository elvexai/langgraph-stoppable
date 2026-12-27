/**
 * What servers tell each other about the runs of a thread, through the checkpointer that they share anyway.
 *
 * Each run has one small checkpoint in a namespace of its own, which LangGraph never looks at. While a model or tool
 * works, the run renews it and looks for a stop there. Between two of them it says that nothing works. That's also how
 * it stays when a run is interrupted, fails or ends, because LangGraph doesn't tell us about those.
 */

import type { RunnableConfig } from "@langchain/core/runnables";
import {
  type BaseCheckpointSaver,
  type CheckpointMetadata,
  type CheckpointTuple,
  emptyCheckpoint,
  type LangGraphRunnableConfig,
  MemorySaver,
} from "@langchain/langgraph";
import { type LogFields, log } from "./log.js";
import type { Stop } from "./stop.js";

const NAMESPACE = "__stoppable__";
const STOP = "__stoppable_stop__";
/** Where LangGraph keeps the resume values of a run, for each step and subgraph. */
export const RESUME_MAP = "__pregel_resume_map";
/** Among those values, from `carryOn`. LangGraph wants keys that look like ids of interrupts. */
export const WAS_STOPPED = "0".repeat(32);
/** Among them too: the tasks that a run left unfinished, whose tools may have worked. Or `ANY_CALL`. */
export const UNSURE = "1".repeat(32);
/** Each call that the new run didn't ask for itself. */
export const ANY_CALL = "*";
const CHECKPOINTER = "__pregel_checkpointer"; // where LangGraph keeps the checkpointer of a run

/** @internal In milliseconds. Tests make them shorter. */
export const times = {
  /** How often a run renews its checkpoint. */
  beat: 2000,
  /** How long another run waits for that, before it believes that the server died. */
  dead: 6000,
  /** How long the end of a call waits for a slow checkpointer. */
  patience: 2000,
  /** How often `stop` with `wait` looks whether the run has ended. */
  poll: 100,
};

/**
 * Another run works in this thread. This one ended before its first model or tool call.
 *
 * This isn't a lock: two runs that start at the same moment can miss each other.
 */
export class ThreadBusy extends Error {
  override name = "ThreadBusy";
  constructor(threadId: string) {
    super(`Another run works in thread ${threadId}`);
  }

  /** `createAgent` puts errors of a middleware into one of its own. `instanceof ThreadBusy` is true for that too. */
  static override [Symbol.hasInstance](value: unknown): boolean {
    for (let e = value; e instanceof Error; e = e.cause) if (e.name === "ThreadBusy") return true;
    return false;
  }
}

/** What is saved about a run. */
export interface Run {
  id: string;
  beat: number;
  working: boolean;
  stopped: boolean;
  runId: string | undefined;
  /** The checkpoint of the graph that it started from. What is older says nothing about this run. */
  start: string | undefined;
  /** The checkpoint of the graph that its last model or tool started from. No tool of a later step has started. */
  step: string | undefined;
}

/** The runs of one thread. */
export class Runs {
  constructor(
    private readonly saver: BaseCheckpointSaver,
    readonly threadId: string,
  ) {}

  #config(id?: string, namespace = NAMESPACE): RunnableConfig {
    const its = { thread_id: this.threadId, checkpoint_ns: namespace };
    return { configurable: id === undefined ? its : { ...its, checkpoint_id: id } };
  }

  /** This run, or the last one. Shallow checkpointers have only the last one, whatever you ask for. */
  async read(id?: string): Promise<Run | undefined> {
    const saved = await this.#get(this.#config(id));
    if (!saved) return undefined;
    const {
      stoppable_beat = 0,
      stoppable_working = false,
      stoppable_run_id,
      stoppable_start,
      stoppable_step,
    } = (saved.metadata ?? {}) as Partial<Saved>;
    const writes = saved.pendingWrites ?? [];
    return {
      id: saved.checkpoint.id,
      beat: stoppable_beat,
      working: stoppable_working,
      stopped: writes.some(([, channel]) => channel === STOP),
      runId: stoppable_run_id,
      start: stoppable_start,
      step: stoppable_step,
    };
  }

  async #get(config: RunnableConfig): Promise<CheckpointTuple | undefined> {
    return this.saver.getTuple(config).catch((e) => {
      // `MemorySaver` breaks if it's read while it saves the first run of a thread
      if (e instanceof TypeError && this.saver instanceof MemorySaver) return undefined;
      throw e;
    });
  }

  async write(id: string, beat: number, working: boolean, its: Partial<Run> = {}): Promise<void> {
    const { runId, start, step } = its;
    const saved: Saved = { stoppable_beat: beat, stoppable_working: working };
    if (runId !== undefined) saved.stoppable_run_id = runId;
    if (start !== undefined) saved.stoppable_start = start;
    if (step !== undefined) saved.stoppable_step = step;
    const metadata = { source: "update", step: 0, parents: {}, ...saved } as CheckpointMetadata;
    await this.saver.put(this.#config(), { ...emptyCheckpoint(), id }, metadata, {});
  }

  /** For a run that hasn't begun. In a place of its own, because a shallow checkpointer has one for all runs. */
  async stopEarly(runId: string): Promise<void> {
    await this.saver.put(this.#early(runId), emptyCheckpoint(), { source: "update", step: 0, parents: {} }, {});
  }

  async stoppedEarly(runId: string): Promise<boolean> {
    return (await this.#get(this.#early(runId))) !== undefined;
  }

  #early(runId: string): RunnableConfig {
    return this.#config(undefined, `${NAMESPACE}:${runId}`);
  }

  /** The checkpoint of the graph with the last new input. Shallow checkpointers often don't have it any more. */
  async lastInput(): Promise<string | undefined> {
    const options = { filter: { source: "input" }, limit: 1 };
    for await (const { checkpoint } of this.saver.list(this.#config(undefined, ""), options)) return checkpoint.id;
    return undefined;
  }

  async stop(id: string): Promise<void> {
    await this.saver.putWrites(this.#config(id), [[STOP, true]], STOP);
  }
}

type Saved = {
  stoppable_beat: number;
  stoppable_working: boolean;
  stoppable_run_id?: string;
  stoppable_start?: string;
  stoppable_step?: string;
};

/** @internal The runs that work in this process, by the id of their checkpoint. */
export const here = new Map<string, Stop>();

/** The runs of this thread, and the checkpoint of the graph that this step started from. */
function placeOf(config: LangGraphRunnableConfig | undefined): { runs: Runs; step: string | undefined } | undefined {
  const { [CHECKPOINTER]: saver, thread_id: threadId, checkpoint_map: map } = config?.configurable ?? {};
  // Not `instanceof`: there can be two copies of the package that has the class
  if (typeof saver?.getTuple !== "function" || threadId === undefined) return undefined;
  return { runs: new Runs(saver, String(threadId)), step: map?.[""] };
}

/**
 * For a tool in `neverRerun`, in a run that saves nothing else: that tools of this step may have worked.
 *
 * Throws if that can't be saved. The tool must not start then, because after a crash nobody would know that it had.
 */
export async function saveStart(config: LangGraphRunnableConfig | undefined): Promise<void> {
  const place = placeOf(config);
  if (!place) return;
  const { runs, step } = place;
  const last = await runs.read();
  if (last && step !== undefined && last.step === step) return; // a tool beside this one has saved it, or the run around this one
  // Not that it works, because nobody renews this. So it keeps no other run out
  await runs.write(idAfter(last?.id), 0, false, { step });
}

/** The part of a `Stop` that other servers see. */
export class Shared {
  readonly #stop: Stop;
  readonly #every: number | null;
  readonly #runId: string | undefined;
  /** Once a model or tool has started. */
  #threadId: string | undefined;
  #id: string | undefined;
  /** As in `Run`. */
  #start: string | undefined;
  #step: string | undefined;
  /** Only that it was there, because it was stopped before it began. */
  #recorded: Promise<void> | undefined;
  /** Saved, and not stopped before that. */
  #begun = false;
  /** Why it isn't saved that the models and tools of now work. */
  unsaved: { error: unknown } | undefined;
  #beat = 0;
  #looked = 0;
  /** By a run that thought this one had died. */
  #replaced = false;
  /** How many models and tools. */
  #working = 0;
  #closing = false;
  #watched: Promise<void> | undefined;
  /** Opening and closing go one after another. */
  #turn: Promise<void> = Promise.resolve();
  #wake: (() => void) | undefined;

  constructor(stop: Stop, signal: AbortSignal, checkEvery: number | null, runId: string | undefined) {
    this.#stop = stop;
    this.#runId = runId;
    this.#every = checkEvery;
    signal.addEventListener("abort", () => this.#wake?.());
  }

  /** Whether the run saves that its models and tools work. If not, `neverRerun` needs `saveStart`. */
  get saves(): boolean {
    return this.#every !== null;
  }

  /** This run, for the log. */
  about(more: LogFields = {}): LogFields {
    return { threadId: this.#threadId, runId: this.#runId, ...more };
  }

  /** The runs of this thread. */
  #find(config: LangGraphRunnableConfig | undefined): Runs | undefined {
    const threadId = config?.configurable?.thread_id;
    if (threadId !== undefined) this.#threadId ??= String(threadId);
    const place = this.saves ? placeOf(config) : undefined;
    if (!place) return undefined;
    this.#step = place.step;
    this.#start ??= this.#step;
    return place.runs;
  }

  /** Saves that this run was there, if it was stopped before its first model or tool. `stop` with `wait` needs it. */
  async record(config: LangGraphRunnableConfig | undefined): Promise<void> {
    const runs = this.#find(config);
    if (!runs || this.#working || (this.#id !== undefined && !this.#recorded)) return;
    this.#recorded ??= this.#record(runs);
    await this.#recorded;
  }

  async #record(runs: Runs): Promise<void> {
    try {
      const last = await runs.read();
      if (last?.working) return; // a shallow checkpointer has one place for both, and that run needs it
      this.#id = idAfter(last?.id);
      await this.#save(runs, this.#id, false);
    } catch (e) {
      log("warn", "Couldn't save that a run was stopped before it began", this.about({ err: e }));
    }
  }

  /** Around a model or tool. Throws `ThreadBusy` if another run works in this thread. */
  async working<T>(config: LangGraphRunnableConfig | undefined, work: () => Promise<T>): Promise<T> {
    const runs = this.#find(config);
    if (!runs) return work();
    const resumes = config?.configurable?.[RESUME_MAP];
    this.#working += 1;
    try {
      if (this.#working === 1)
        this.#turn = this.#turn.catch(() => {}).then(() => this.#open(runs, WAS_STOPPED in (resumes ?? {})));
      await this.#turn;
    } catch (e) {
      this.#working -= 1;
      throw e;
    }
    let closing: Promise<void> | undefined;
    let left = false;
    const leave = () => {
      if (left) return;
      left = true;
      this.#working -= 1;
      if (this.#working === 0 && this.#watched) closing = this.#close(this.#watched);
    };
    // LangGraph ends a cancelled run at once. A tool that ignores that must not keep the next run out.
    const signal = config?.signal;
    signal?.addEventListener("abort", leave, { once: true });
    if (signal?.aborted) leave();
    try {
      return await work();
    } finally {
      signal?.removeEventListener("abort", leave);
      leave();
      await closing;
    }
  }

  async #open(runs: Runs, wasStopped: boolean): Promise<void> {
    this.#closing = false;
    this.unsaved = undefined;
    // Saved before the model or tool starts. Else nobody would know if the server died just after that.
    try {
      if (!this.#begun || this.#id === undefined) await this.#begin(runs, wasStopped);
      else {
        // The look is there so that nothing starts after a stop between two steps. At the same time, because each may be
        // a trip to a database far away.
        if (this.#wasAway()) await this.#look(runs, this.#id);
        await Promise.all([this.#save(runs, this.#id, true), this.#look(runs, this.#id)]);
      }
    } catch (e) {
      if (e instanceof ThreadBusy) {
        log("debug", "Run refused, because another one works in this thread", this.about());
        throw e;
      }
      this.unsaved = { error: e };
      const message = "Couldn't save that a run works. It continues, and tries again until it works";
      log("warn", message, this.about({ err: e }));
      if (wasStopped) this.#stop._end("before_crash");
    }
    this.#watched = this.#watch(runs, wasStopped, this.#every as number);
  }

  async #close(watched: Promise<void>): Promise<void> {
    this.#watched = undefined;
    this.#turn = watched;
    this.#closing = true;
    this.#wake?.();
    let timer: NodeJS.Timeout | undefined;
    const patience = new Promise<void>((resolve) => {
      timer = setTimeout(() => {
        const message = "The checkpointer is slow. Others may think for a moment that this run still works";
        log("warn", message, this.about());
        resolve();
      }, times.patience);
    });
    await Promise.race([watched, patience]).finally(() => clearTimeout(timer));
  }

  /** If it fails somewhere, call it again. */
  async #begin(runs: Runs, wasStopped: boolean): Promise<string> {
    if (this.#id === undefined) {
      let last = await runs.read();
      if (last?.working) last = await this.#unlessAlive(runs, last);
      // Kept from here on. With another id at the next try, this run would wait for itself, and miss a stop
      this.#id = idAfter(last?.id);
    } else await this.#look(runs, this.#id);
    const id = this.#id;
    await this.#save(runs, id, true);
    this.#looked = performance.now();
    // Looks after it saved, and `stop` does it the other way round. So one of them sees the other
    const early = this.#runId !== undefined && (await runs.stoppedEarly(this.#runId));
    if (early || wasStopped) {
      this.#stop._end(early ? "before_start" : "before_crash");
      await runs.stop(id); // for the case that this one dies too
    }
    this.#begun = true;
    return id;
  }

  /** Waits until that run isn't working any more, or must have died. Compares no clocks of two servers. */
  async #unlessAlive(runs: Runs, last: Run): Promise<Run> {
    const end = performance.now() + times.dead;
    while (performance.now() < end && !this.#stop.stopped) {
      await this.#pause(times.beat / 8);
      if (this.#closing) throw new ThreadBusy(runs.threadId); // the model or tool ended first: nothing to save
      const seen = (await runs.read()) ?? last;
      if (!seen.working) return seen;
      if (seen.id !== last.id || seen.beat !== last.beat) throw new ThreadBusy(runs.threadId);
    }
    if (!this.#stop.stopped) {
      const message = "The last run of this thread seems to have died. Starting without it";
      log("info", message, this.about({ lastRunId: last.runId }));
    }
    return (await runs.read()) ?? last;
  }

  /** Never rejects. */
  async #watch(runs: Runs, wasStopped: boolean, every: number): Promise<void> {
    let nextBeat = performance.now() + times.beat;
    let failed = !this.#begun; // there was a warning already
    log("debug", "Listener started", this.about());
    while (true) {
      if (this.#id !== undefined) here.set(this.#id, this.#stop);
      const left = nextBeat - performance.now();
      await this.#pause(left > 0 && (this.#stop.stopped || left < every) ? left : every);
      if (this.#closing) break;
      try {
        let id = this.#begun ? this.#id : undefined;
        if (id === undefined) id = await this.#begin(runs, wasStopped);
        else if (!this.#stop.stopped || this.#wasAway()) await this.#look(runs, id);
        if (performance.now() >= nextBeat) {
          await this.#save(runs, id, true);
          nextBeat = performance.now() + times.beat;
        }
        failed = false;
      } catch (e) {
        // LangGraph itself says it if the checkpointer is gone for good
        if (!failed) log("warn", "Couldn't look for a stop. Trying again until it works", this.about({ err: e }));
        failed = true;
      }
    }
    log("debug", "Listener ended", this.about());
    const id = this.#id;
    if (id === undefined) return;
    try {
      if (this.#wasAway()) await this.#look(runs, id);
      await this.#save(runs, id, false);
    } catch (e) {
      log("warn", "Couldn't save that a run stopped working", this.about({ err: e }));
    }
    here.delete(id);
  }

  /** So long that another run may have begun. Then this one has to look before it saves anything. */
  #wasAway(): boolean {
    return performance.now() - this.#looked > times.beat;
  }

  async #look(runs: Runs, id: string): Promise<void> {
    const seen = await runs.read(id);
    this.#looked = performance.now();
    if (!seen) return;
    if (seen.id > id)
      this.#replaced = true; // the checkpointer is shallow, and the place belongs to another run now
    else if (seen.id < id)
      await this.#save(runs, id, true); // an older run wrote over this one before it knew
    else if (seen.stopped) this.#stop._end("checkpointer");
  }

  async #save(runs: Runs, id: string, working: boolean): Promise<void> {
    if (this.#replaced) return;
    this.#beat += 1;
    await runs.write(id, this.#beat, working, { runId: this.#runId, start: this.#start, step: this.#step });
  }

  /** Ends sooner at a stop, and when the work is done. */
  async #pause(ms: number): Promise<void> {
    if (this.#closing) return;
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, ms);
      this.#wake = () => {
        clearTimeout(timer);
        resolve();
      };
    });
    this.#wake = undefined;
  }
}

/** @internal Checkpointers sort by id, and ids start with the time. So a server whose clock is behind needs some help. */
export function idAfter(last: string | undefined): string {
  const { id } = emptyCheckpoint();
  if (last === undefined || id > last) return id;
  const next = (BigInt(`0x${last.replaceAll("-", "")}`) + 1n).toString(16).padStart(32, "0");
  return next.replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, "$1-$2-$3-$4-$5");
}
