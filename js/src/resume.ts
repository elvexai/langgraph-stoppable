/**
 * Resumes a graph that waits at an `interrupt()`.
 *
 * LangGraph's `new Command({ resume })` takes values that it shouldn't: a plain "yes" from an old card approves
 * whatever is asked now, and in a task with several tools the value can go to another tool. It also saves the value
 * for good only when the tool ends or interrupts again, so a crash before that can lose it.
 */

import { AIMessage, ToolMessage } from "@langchain/core/messages";
import type { RunnableConfig } from "@langchain/core/runnables";
import { type BaseCheckpointSaver, Command, type StateSnapshot } from "@langchain/langgraph";
import { resumeWith } from "./calls.js";
import { log } from "./log.js";
import { callsOf } from "./messages.js";
import { ANY_CALL, here, type Run, Runs, times, UNSURE, WAS_STOPPED } from "./shared.js";

/** What you can resume an interrupt with: anything that JSON can hold. */
export type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };

/** A compiled graph, or an agent from `createAgent` or `createDeepAgent`. */
export interface Graph {
  checkpointer?: BaseCheckpointSaver | boolean | undefined;
  getState(config: RunnableConfig, options?: { subgraphs?: boolean }): Promise<StateSnapshot>;
}

/** The id of an interrupt, from `openInterrupts`. */
export type InterruptId = string & { readonly __brand: "InterruptId" };

/** An interrupt that nobody has resumed yet. */
export interface OpenInterrupt<T = unknown> {
  /** What `resume` needs to know which one you mean. */
  readonly id: InterruptId;
  /** What the tool or node passed to `interrupt()`. */
  readonly value: T;
}

/** This interrupt isn't open any more: it was resumed already, or the conversation went on. */
export class NotWaiting extends Error {
  override name = "NotWaiting";
  readonly ids: ReadonlySet<string>;

  constructor(ids: Iterable<string>) {
    const sorted = [...ids].sort();
    super(sorted.length ? `No open interrupt with id ${sorted.join(", ")}` : "Nothing to resume with");
    this.ids = new Set(sorted);
  }
}

/** Several unfinished tools share the interrupted task, so LangGraph may give the resume value to the wrong one. */
export class SharedTask extends Error {
  override name = "SharedTask";

  constructor() {
    super(
      "Several unfinished tools share the interrupted task, so LangGraph may give the resume value to the wrong one. " +
        'Give each call a task of its own: `new Send("tools", ...)` for each call, or `createAgent`.',
    );
  }
}

const GIVEN = "__stoppable_resume__"; // LangGraph ignores saved writes of tasks that it doesn't know
const RESUME = "__resume__";
const UNFINISHED: ReadonlySet<string> = new Set([RESUME, "__interrupt__", "__error__"]); // what a task can write before its result
const PUSH = "__pregel_push"; // the start of the path of a task that somebody started with `Send`
const SENDS = "__pregel_tasks"; // where the checkpoint has what was sent

/** `before` is how many resume values LangGraph had saved for the task when this one was given. */
type Given = Record<string, { value: JsonValue; before: number }>;
/** One saved resume value. `by` says which call of `resume` saved it. */
interface Saved {
  id: string;
  value: JsonValue;
  before: number;
  by: string;
}
type Task = StateSnapshot["tasks"][number];

/**
 * The interrupts that nobody has resumed yet. After a crash, LangGraph itself also lists some that somebody has.
 *
 * @param graph The compiled graph or agent that you run, or one that was built the same way. It needs a
 *   checkpointer.
 * @param config The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`.
 */
export async function openInterrupts<T = unknown>(graph: Graph, config: RunnableConfig): Promise<OpenInterrupt<T>[]> {
  const state = await graph.getState(config);
  const given = await readGiven(saverOf(graph), state);
  return interruptsOf(state).filter((q) => !(q.id in given)) as OpenInterrupt<T>[];
}

/** What you can set for `resume`. */
export interface ResumeOptions {
  /** For tools that share a task and always interrupt in the same order. Turns off `SharedTask`. */
  allowSharedTask?: boolean | undefined;
}

/**
 * Checks and saves resume values, and gives the input that resumes the graph.
 *
 * **Use one lock for the thread around this and the run.** A second `resume` has to wait until that run ends.
 *
 * ```ts
 * const command = await resume(graph, { [pending.id]: "yes" }, config);
 * for await (const part of await graph.stream(command, { ...config, control: new Stop() })) { ... }
 * ```
 *
 * You can resume some of the interrupts. The others are open again when that run ends.
 *
 * Throws `NotWaiting` if an interrupt isn't open any more, and `SharedTask` if the value could go to the wrong tool.
 *
 * @param graph The compiled graph or agent that you run, or one that was built the same way. It needs a
 *   checkpointer.
 * @param values One resume value for each interrupt that you want to resume, by its id. The tool gets it as the
 *   result of `interrupt()`.
 * @param config The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`.
 * @param options For tools that share a task.
 */
export async function resume(
  graph: Graph,
  values: Readonly<Record<string, JsonValue>>,
  config: RunnableConfig,
  options: ResumeOptions = {},
): Promise<Command<Record<string, JsonValue>>> {
  const saver = saverOf(graph);
  const state = await graph.getState(config, { subgraphs: true });
  const given = await readGiven(saver, state);
  const waiting = new Set<string>(interruptsOf(state).flatMap((q) => (q.id in given ? [] : [q.id])));
  const ids = Object.keys(values).sort();
  const wrong = ids.filter((id) => !waiting.has(id));
  const refused = (why: string) =>
    log("debug", `Decision refused, because ${why}`, { threadId: config.configurable?.thread_id, interruptIds: ids });
  if (!ids.length || wrong.length) {
    refused("the interrupt isn't open");
    throw new NotWaiting(wrong);
  }
  if (!options.allowSharedTask && (await sharesTask(saver, graph, state))) {
    refused("several tools share a task");
    throw new SharedTask();
  }
  const counts = await countSaved(saver, state);
  // Two calls can get here at the same time. Savers keep the first write with the same id, so see whose it was.
  // In the same order for everybody, so that the first interrupt decides about the others.
  const by = crypto.randomUUID();
  for (const id of ids) {
    const mine: Saved = { id, value: values[id] as JsonValue, before: counts.get(id) ?? 0, by };
    await saver.putWrites(whereOf(state), [[GIVEN, mine]], `${GIVEN}${id}`);
    const first = (await savedValues(saver, state)).find((saved) => saved.id === id);
    if (first?.by !== by) {
      refused("another one was first");
      throw new NotWaiting([id]);
    }
  }
  // The tools beside it that a crash left unfinished run again too
  const crashed = unfinished(state, given, counts).length > 0;
  const unsure = crashed ? unsureOf(state, given, counts, await runsOf(saver, config).read()) : undefined;
  return new Command({ resume: resumeWith({ ...values, ...unsure }, Object.keys(given)) });
}

/**
 * The input that makes a run go on whose worker died. Use it instead of `null`.
 *
 * ```ts
 * const input = await carryOn(graph, config);
 * for await (const part of await graph.stream(input, { ...config, control: new Stop() })) { ... }
 * ```
 *
 * With `null`, LangGraph can ask again what the user had decided just before the crash. And if the user had stopped that
 * run, it would go on anyway. With this, it only saves that it was stopped.
 *
 * **Tools that were working when the worker died run again from their start**, as always in LangGraph. If one of them
 * can't safely run twice, name it in the `neverRerun` of `stoppableMiddleware`, or send a new message instead. The
 * model then reads that it may or may not have taken effect.
 *
 * @param graph The compiled graph or agent that you run, or one that was built the same way. It needs a
 *   checkpointer.
 * @param config The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`.
 */
export async function carryOn(
  graph: Graph,
  config: RunnableConfig,
): Promise<Command<Record<string, JsonValue>> | null> {
  const saver = saverOf(graph);
  const state = await graph.getState(config, { subgraphs: true });
  const given = await readGiven(saver, state);
  // Read after the state: a value that LangGraph saved in between must not be given again.
  const counts = await countSaved(saver, state);
  const lost = findLost(state, given, counts);
  const lostDecisions = Object.keys(lost).length;
  // Not `next`: that can be empty although the step isn't done
  if (state.tasks.length) {
    const runs = runsOf(saver, config);
    const last = await runs.read();
    // A run that was interrupted had ended. A stop after that says nothing about the decision.
    // Nor if it died while it worked, and a later run got as far as this interrupt.
    const now: string = state.config.configurable?.checkpoint_id ?? "";
    const workedHere = last?.working && (last.step === undefined || last.step >= now);
    if (last?.stopped && (workedHere || !interruptsOf(state).length) && !(await isOlder(runs, last))) {
      lost[WAS_STOPPED] = true;
    }
    Object.assign(lost, unsureOf(state, given, counts, last));
  }
  if (!Object.keys(lost).length) return null;
  const wasStopped = WAS_STOPPED in lost;
  log("info", "Continuing after a crash", { threadId: config.configurable?.thread_id, lostDecisions, wasStopped });
  return new Command({ resume: resumeWith(lost, Object.keys(given)) });
}

/**
 * Stops what runs in a thread. Works on every server that uses the same checkpointer.
 *
 * ```ts
 * await stop(graph, { configurable: { thread_id: threadId } }, { runId });
 * ```
 *
 * The run needs a `Stop`, and sees this the next time it looks: after half a second, if you didn't change that.
 *
 * With the `runId` that you gave to its `Stop`, it stops only that run, also if it hasn't begun yet. Without one, it
 * stops the latest run that has begun. If yours has ended and another one has begun, it stops that one.
 *
 * **It resolves once the stop is saved, not once the run has ended.** Before you send the next message, wait for the
 * stream to end. If another process reads the stream, use `wait`:
 *
 * ```ts
 * await stop(graph, config, { runId, wait: 10_000 });
 * ```
 *
 * When that resolves, the run has ended and everything is saved. If it can't be sure in time, it throws an error with
 * the name `"TimeoutError"`. The stop is saved all the same, so you can call it again. It can't be sure about a run that
 * failed, was cancelled or hasn't begun, for example, even if nothing works any more. The Stopping guide has the whole
 * list.
 *
 * Returns `false` if no model or tool was working when you called it. That isn't an error: the run is over, it's
 * between two steps, or it hasn't begun yet and stops as soon as it begins, if you passed its `runId`.
 *
 * @param graph The compiled graph or agent that you run, or one that was built the same way. It needs a
 *   checkpointer.
 * @param config The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`.
 * @param options Which run to stop.
 * @param options.runId Stop only the run whose `Stop` has this `runId`. Without it, the latest run of the
 *   thread is stopped.
 * @param options.wait Resolve only when the run has ended, and wait up to this many milliseconds for that. Throws a
 *   `TimeoutError` if it can't be sure in time. Leave it out to resolve as soon as the stop is saved.
 */
export async function stop(
  graph: Graph,
  config: RunnableConfig,
  { runId, wait }: { runId?: string | undefined; wait?: number | undefined } = {},
): Promise<boolean> {
  const runs = runsOf(saverOf(graph), config);
  const last = await findAndStop(runs, runId);
  const runState = !last ? "not_found" : last.working ? "working" : "not_working";
  const its = { threadId: runs.threadId, runId: runId ?? last?.runId, runState };
  log("info", `Stop requested, run state: ${runState}`, its);
  if (last) here.get(last.id)?._end("same_process"); // spares a run in this process the wait until it looks
  if (wait !== undefined) await untilEnded(graph, runs, config, runId, wait, last !== undefined);
  return last?.working ?? false;
}

async function untilEnded(
  graph: Graph,
  runs: Runs,
  config: RunnableConfig,
  runId: string | undefined,
  wait: number,
  found: boolean,
): Promise<void> {
  const { checkpoint_id: _id, checkpoint_ns: _ns, ...configurable } = config.configurable ?? {};
  const end = performance.now() + wait;
  let begun = found;
  let seen = "";
  let since = 0;
  while (true) {
    const run = await runs.read();
    begun ||= run !== undefined && (runId === undefined || run.runId === runId);
    if (run && begun) {
      // If it's a newer one by now, that one has to end too
      const beat = `${run.id} ${run.beat}`;
      if (beat !== seen) [seen, since] = [beat, performance.now()];
      if (run.working) {
        if (performance.now() - since > times.dead) return; // its server died. The next run believes that after the same time
      } else if (await hasEnded(graph, { configurable }, run)) return;
    }
    const left = end - performance.now();
    if (left <= 0) {
      const message = `Not sure after ${wait} ms that the run in thread ${runs.threadId} has ended`;
      throw new DOMException(message, "TimeoutError"); // like `AbortSignal.timeout`
    }
    await new Promise((resolve) => setTimeout(resolve, Math.min(left, times.poll)));
  }
}

/** For a run without a working model or tool. It may be between two steps, or in a node that we don't know. */
async function hasEnded(graph: Graph, config: RunnableConfig, run: Run): Promise<boolean> {
  const state = await graph.getState(config);
  const id: string = state.config.configurable?.checkpoint_id ?? "";
  // With the durability "exit", LangGraph saves nothing before the end, and with "async" it can be late
  if (run.start === undefined || id < run.start) return false;
  // Not `next`, which is also empty when all tasks of a step are done and the step isn't
  if (!state.tasks.length) return true;
  // Errors don't count, because the tasks beside a failed one may still save something. Interrupts only count if this
  // run raised them: after a resume, the old ones still show while their tools work again.
  if (id === run.start) return false;
  const given = await readGiven(saverOf(graph), state);
  const left = state.tasks.filter((task) => task.result === undefined);
  return left.length > 0 && left.every((task) => task.interrupts.some((i) => i.id !== undefined && !(i.id in given)));
}

async function findAndStop(runs: Runs, runId: string | undefined): Promise<Run | undefined> {
  let last = await runs.read();
  if (runId !== undefined && last?.runId !== runId) {
    await runs.stopEarly(runId);
    last = await runs.read(); // again, because it may have begun just before that
    if (last?.runId !== runId) return undefined;
  }
  if (last) await runs.stop(last.id); // also if it isn't working: it may be between two steps
  return last;
}

function runsOf(saver: BaseCheckpointSaver, config: RunnableConfig): Runs {
  const id = config.configurable?.thread_id;
  if (id === undefined) throw new Error("The config needs a `thread_id`");
  return new Runs(saver, String(id));
}

function saverOf(graph: Graph): BaseCheckpointSaver {
  if (typeof graph.checkpointer !== "object") {
    throw new Error("This needs a graph that was compiled with a checkpointer");
  }
  return graph.checkpointer;
}

/** Whether the thread got new input after this run. The run with that input can have died before it saved itself. */
async function isOlder(runs: Runs, { step }: Run): Promise<boolean> {
  const latest = await runs.lastInput();
  return latest !== undefined && step !== undefined && step < latest;
}

/** For `neverRerun`: what may have worked already. */
function unsureOf(
  state: StateSnapshot,
  given: Given,
  counts: Map<string, number>,
  last: Run | undefined,
): Record<string, JsonValue> {
  const tasks = unfinished(state, given, counts);
  if (!last) return {}; // each run saves it before it starts such a tool
  if (!tasks.length && interruptsOf(state).length) return {}; // it only waits. Then nothing of a later step can have started from here
  const now: string = state.config.configurable?.checkpoint_id ?? "";
  // It ended between two steps, such as in a planned shutdown. Nothing of this one has started
  if (last.step !== undefined && last.step < now) return {};
  // The last checkpoint never arrived, so its tasks get new ids
  if (last.step !== undefined && last.step > now) return { [UNSURE]: ANY_CALL };
  return tasks.length ? { [UNSURE]: tasks } : {};
}

/** The tasks that didn't end, also inside subgraphs. Not those that wait for a decision: they have ended. */
function unfinished(state: StateSnapshot, given: Given, counts: Map<string, number>): string[] {
  const inside: string = state.config.configurable?.checkpoint_ns ?? "";
  return state.tasks.flatMap((task) => {
    if (task.result !== undefined) return [];
    const inner = innerState(task);
    if (inner?.tasks.length) return unfinished(inner, given, counts);
    const ids = task.interrupts.flatMap(({ id }) => id ?? []);
    if (ids.length && (!ids.some((id) => id in given) || ids.every((id) => counts.get(id) === Infinity))) return [];
    return [`${inside ? `${inside}|` : ""}${task.name}:${task.id}`];
  });
}

function whereOf(state: StateSnapshot): RunnableConfig {
  const { thread_id, checkpoint_ns = "", checkpoint_id } = state.config.configurable ?? {};
  return { configurable: { thread_id, checkpoint_ns, checkpoint_id } };
}

function interruptsOf(state: StateSnapshot): OpenInterrupt[] {
  return state.tasks
    .filter((task) => task.result === undefined)
    .flatMap((task) => task.interrupts)
    .flatMap(({ id, value }) => (id === undefined ? [] : [{ id: id as InterruptId, value }]));
}

/** The values that `resume` saved. They belong to one checkpoint, so they go when the graph moves on. */
async function readGiven(saver: BaseCheckpointSaver, state: StateSnapshot): Promise<Given> {
  if (!interruptsOf(state).length) return {};
  return Object.fromEntries((await savedValues(saver, state)).map((saved) => [saved.id, saved]));
}

async function savedValues(saver: BaseCheckpointSaver, state: StateSnapshot): Promise<Saved[]> {
  const saved = await saver.getTuple(whereOf(state));
  return (saved?.pendingWrites ?? []).flatMap(([, channel, value]) => (channel === GIVEN ? [value as Saved] : []));
}

/** Resume values that LangGraph doesn't have, because the worker died before it saved them. */
function findLost(state: StateSnapshot, given: Given, saved: Map<string, number>): Record<string, JsonValue> {
  const lost: Record<string, JsonValue> = {};
  for (const { id } of interruptsOf(state)) {
    const its = given[id];
    // It may have saved one after all, and only not said so. Given again, it would resume the tool's next interrupt.
    if (its && (saved.get(id) ?? 0) <= its.before) lost[id] = its.value;
  }
  return lost;
}

/** How many resume values LangGraph has saved for the task of each interrupt. */
async function countSaved(saver: BaseCheckpointSaver, state: StateSnapshot): Promise<Map<string, number>> {
  const counts = new Map<string, number>();
  for (const [snapshot, task] of interrupted(state)) {
    const saved = await saver.getTuple(snapshot.config);
    const writes = (saved?.pendingWrites ?? []).filter(([id]) => id === task.id);
    const resumes = writes.filter(([, channel]) => channel === RESUME).flatMap(([, , value]) => value);
    // LangGraph 1.7 says that a task is still interrupted when it has finished, as long as another one of the same step is
    const finished = writes.some(([, channel]) => !UNFINISHED.has(channel));
    const count = finished ? Number.POSITIVE_INFINITY : resumes.length;
    for (const { id } of task.interrupts) if (id !== undefined) counts.set(id, count);
  }
  return counts;
}

/** The interrupted tasks, also inside subgraphs. */
function* interrupted(state: StateSnapshot): Generator<[StateSnapshot, Task]> {
  for (const task of state.tasks) {
    if (task.result !== undefined) continue;
    const inner = innerState(task);
    if (inner) yield* interrupted(inner);
    else if (task.interrupts.length) yield [state, task];
  }
}

function innerState(task: Task): StateSnapshot | undefined {
  return task.state && "tasks" in task.state ? task.state : undefined;
}

async function sharesTask(saver: BaseCheckpointSaver, graph: object, state: StateSnapshot): Promise<boolean> {
  const { nodes = {} } = ("graph" in graph ? graph.graph : graph) as { nodes?: Record<string, { bound: object }> };
  for (const task of state.tasks) {
    const node = nodes[task.name]?.bound;
    if (!node || task.result !== undefined || !task.interrupts.length) continue;
    const inner = innerState(task);
    if (inner) {
      if (await sharesTask(saver, node, inner)) return true;
      continue;
    }
    // Not `instanceof ToolNode`, because LangChain has one of its own.
    if (!("tools" in node && "handleToolErrors" in node)) continue;
    let got: unknown = state.values;
    if (task.path?.[0] === PUSH) {
      const sends = (await saver.getTuple(state.config))?.checkpoint.channel_values[SENDS];
      got = Array.isArray(sends) ? sends[task.path[1] as number]?.args : undefined;
    }
    if (countCalls(got) !== 1) return true;
  }
  return false;
}

/** How many unfinished calls a `ToolNode` has to run. 0 if that can't be seen. */
function countCalls(got: unknown): number {
  if (typeof got !== "object" || got === null) return 0;
  if ("lg_tool_call" in got) return 1; // from `createAgent`
  const messages: unknown = "messages" in got ? got.messages : got;
  if (!Array.isArray(messages)) return 0;
  const answered = new Set(messages.filter((m) => ToolMessage.isInstance(m)).map((m) => m.tool_call_id));
  const last = messages.findLast((m) => AIMessage.isInstance(m));
  return callsOf(last).filter((c) => !answered.has(c.id)).length;
}
