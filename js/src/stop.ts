/** The stop itself: one object per run, which travels as LangGraph's own `control`. */

import { AsyncLocalStorage } from "node:async_hooks";
import type { BaseMessage, HumanMessage } from "@langchain/core/messages";
import { getConfig, type LangGraphRunnableConfig, RunControl } from "@langchain/langgraph";
import { log } from "./log.js";
import { noteMessage, type StopNotices } from "./messages.js";
import { Shared } from "./shared.js";

/** How a stop reached its run, for the log. */
export type Source = "stop_object" | "same_process" | "checkpointer" | "before_start" | "before_crash";

/** What you can give to a `Stop`. */
export interface StopOptions {
  /**
   * How many milliseconds the run waits between two looks for a stop in the checkpointer. 500 if left out. With `null`,
   * it doesn't look: only `Stop.stop()` stops it, and nobody sees that it runs. It then saves only that a tool in
   * `neverRerun` starts.
   */
  checkEvery?: number | null | undefined;
  /**
   * A name for this run, such as an id that your client made up. Then `stop(graph, config, { runId })` stops only this
   * run, also if the stop arrives before it has begun. Use a new one for each run.
   */
  runId?: string | undefined;
}

/**
 * The tools that run side by side. Each tool call opens a new level, for an agent that the tool may run: that one has
 * tools of its own, and usually the same stop.
 */
export class Level {
  #count = 0;
  #waiting: (() => void)[] = [];

  readonly #stop: Stop; // private, because `initChatModel` turns the whole config into JSON

  constructor(stop: Stop) {
    this.#stop = stop;
  }

  get stop(): Stop {
    return this.#stop;
  }

  enter(): void {
    this.#count += 1;
  }

  leave(): void {
    this.#count -= 1;
    if (this.#count === 0) for (const go of this.#waiting.splice(0)) go();
  }

  /** Resolves when none of its tools is running. */
  async idle(): Promise<void> {
    if (this.#count > 0) await new Promise<void>((resolve) => this.#waiting.push(resolve));
  }
}

/**
 * Makes one run stoppable. Make a new one for each run.
 *
 * ```ts
 * for await (const part of await graph.stream(input, { ...config, control: new Stop({ runId }) })) { ... }
 *
 * await stop(graph, config, { runId }); // on any server. The stream then ends by itself
 * ```
 *
 * If you have the object at hand, its own `stop()` does the same without the checkpointer.
 *
 * It's also a normal `RunControl`: `requestDrain()` still does what LangGraph says it does.
 */
export class Stop extends RunControl {
  readonly #controller = new AbortController();
  readonly #shared: Shared;

  /** @param options How often it looks for a stop, and a name for the run. */
  constructor({ checkEvery = 500, runId }: StopOptions = {}) {
    super();
    this.#shared = new Shared(this, this.#controller.signal, checkEvery, runId);
  }

  /** @internal Not in `_run`, because `initChatModel` turns the whole config into JSON. */
  get _shared(): Shared {
    return this.#shared;
  }

  /** @internal */
  readonly _run = {
    signal: this.#controller.signal,
    stopped: new Promise<undefined>((resolve) => {
      this.#controller.signal.addEventListener("abort", () => resolve(undefined));
    }),
    /** Calls that the model asked for in this run, and that haven't started. */
    asked: new Set<string>(),
    /** All calls that the model asked for in this run. */
    mine: new Set<string>(),
    /** Always the same, so that no conversation gets two notes. */
    noteId: `stoppable_${crypto.randomUUID()}`,
    level: new Level(this),
  };

  /** Stop the run. It's fine to call it more than once, and before or after the run. */
  stop(): void {
    this._end("stop_object");
  }

  /** @internal */
  _end(source: Source): void {
    if (this.stopped) return;
    this.#controller.abort(new DOMException("The user stopped the run", "AbortError"));
    log("info", `Stop received, source: ${source}`, this.#shared.about({ source }));
  }

  /** Whether somebody stopped the run. After the stream has ended, it tells you whether it ended early. */
  get stopped(): boolean {
    return this.#controller.signal.aborted;
  }
}

/** The level that a tool runs in. LangGraph can't carry it: `getConfig()` in a tool has no `control`. */
export const levels = new AsyncLocalStorage<Level>();

/** The level that this node belongs to. */
export function levelOf(stop: Stop): Level {
  const level = levels.getStore();
  return level?.stop === stop ? level : stop._run.level;
}

/** One signal for all of these and the stop. */
export function joinSignals(stop: Stop, ...signals: (AbortSignal | undefined)[]): AbortSignal {
  return AbortSignal.any([stop._run.signal, ...signals.filter((s) => s !== undefined)]);
}

/**
 * The `Stop` of the run that this node or tool belongs to.
 *
 * @param config What LangGraph passes to a node or tool. It's only needed where there is no
 *   `AsyncLocalStorage`, and in a tool that doesn't run through this package.
 */
export function currentStop(config: LangGraphRunnableConfig | undefined = getConfig()): Stop | undefined {
  return config?.control instanceof Stop ? config.control : levels.getStore()?.stop;
}

/**
 * Whether the user stopped this run. For your own nodes: the ones after a stop still run.
 *
 * @param config What LangGraph passes to a node or tool. It's only needed where there is no
 *   `AsyncLocalStorage`, and in a tool that doesn't run through this package.
 */
export function stopped(config?: LangGraphRunnableConfig): boolean {
  return currentStop(config)?.stopped ?? false;
}

/**
 * The note that the user stopped here. Empty if nobody did.
 *
 * It has the same id in the whole run. So you can add it more than once, and `messagesStateReducer` keeps one.
 *
 * @param notices Other texts for what the model is told after a stop.
 */
export function note(notices?: Partial<StopNotices>): HumanMessage[] {
  const stop = currentStop();
  if (!stop?.stopped) return [];
  const message = noteMessage(stop._run.noteId, notices);
  return message ? [message] : [];
}

/** `note`, if these messages don't have it. */
export function missingNote(messages: readonly BaseMessage[], notices?: Partial<StopNotices>): HumanMessage[] {
  return note(notices).filter(({ id }) => !messages.some((m) => m.id === id));
}
