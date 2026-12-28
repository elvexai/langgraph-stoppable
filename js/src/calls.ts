/** Model and tool calls that a stop can end from inside, so that the graph finishes normally. */

import { BaseCallbackHandler, type NewTokenIndices } from "@langchain/core/callbacks/base";
import { AIMessage, type BaseMessage, RemoveMessage, type ToolMessage } from "@langchain/core/messages";
import type { ChatGenerationChunk } from "@langchain/core/outputs";
import { mergeConfigs, type RunnableConfig } from "@langchain/core/runnables";
import { AsyncLocalStorageProviderSingleton } from "@langchain/core/singletons";
import {
  type GraphInterrupt,
  getConfig,
  isGraphBubbleUp,
  isGraphInterrupt,
  type LangGraphRunnableConfig,
  REMOVE_ALL_MESSAGES,
} from "@langchain/langgraph";
import { type LogFields, log } from "./log.js";
import { callsOf, type RepairOptions, repair, type StopNotices, standIn } from "./messages.js";
import { ANY_CALL, RESUME_MAP, saveStart, UNSURE } from "./shared.js";
import { currentStop, joinSignals, Level, levelOf, levels, missingNote, type Stop, stopped } from "./stop.js";

const DEFAULT_TIMEOUT = 5000;
const EARLIER = Symbol("earlier");

/**
 * The resume values for LangGraph, which hands this object on to the tools as it is. `earlier` are the interrupts of
 * this step that were resumed before. A tool that raises one again may have done its work already, in a run that died.
 */
export function resumeWith<T extends object>(values: T, earlier: Iterable<string>): T {
  return Object.defineProperty({ ...values }, EARLIER, { value: new Set(earlier) });
}

/** What you can set for a model call. */
export interface CallOptions {
  /**
   * How many milliseconds to wait, after a stop, for the model call or tool that was cut off to end. Then the run ends
   * without it. 5000 if left out. Before a stop, there is no limit: they can take as long as they need.
   */
  stopTimeout?: number | undefined;
}

/** What you can set for a tool call. */
export interface ToolCallOptions extends CallOptions {
  /** Other texts for what the model is told after a stop. */
  notices?: Partial<StopNotices> | undefined;
  /**
   * Names of tools that `carryOn` must not run again if they may have worked before a crash. The model reads that they
   * may or may not have taken effect. Use it with `durability: "sync"`, else a crash can lose the call itself, and the
   * model asks for it again.
   */
  neverRerun?: readonly string[] | undefined;
}

/** A model call that a stop ended. `message` is the text so far, or `undefined` if there was none. */
export class CutOff {
  /** @param message The text so far, or `undefined` if there was none. */
  constructor(readonly message: AIMessage | undefined) {}
}

/** Hears what a model streams. Only the last attempt counts, since retries and fallbacks start again. */
class Listener extends BaseCallbackHandler {
  name = "stoppable_listener";
  override awaitHandlers = true; // otherwise LangChain calls it later, from a queue
  readonly #hidden = new Set<string>();
  #run: string | undefined;
  #id: string | undefined;
  #text = "";

  override handleChatModelStart(
    _model: unknown,
    _messages: unknown,
    runId: string,
    _parentRunId?: string,
    _extra?: unknown,
    tags?: string[],
  ): void {
    // LangGraph doesn't show what a model with such a tag says
    if (tags?.some((tag) => tag === "nostream" || tag === "langsmith:nostream")) this.#hidden.add(runId);
  }

  override handleLLMNewToken(
    token: string,
    _index: NewTokenIndices,
    runId: string,
    _parentRunId?: string,
    _tags?: string[],
    fields?: { chunk?: unknown },
  ): void {
    const message = (fields?.chunk as ChatGenerationChunk | undefined)?.message;
    if (this.#hidden.has(runId)) return;
    if (runId !== this.#run) {
      this.#run = runId;
      this.#id = undefined;
      this.#text = "";
    }
    this.#id ??= message?.id;
    // Some models, such as Google's Interactions API, only tell the text. LangGraph shows that, too
    this.#text += message ? message.text : token;
  }

  /** Only the text. Half a thought has no signature, half a call no arguments, and half a reply no id that the
   * provider knows. Any of them would make the next request fail. */
  textSoFar(): AIMessage | undefined {
    if (!this.#text.trim()) return undefined;
    return new AIMessage({ content: this.#text, id: this.#id ?? `run-${this.#run}` });
  }
}

/**
 * Runs a model. A stop ends it at once, and gives back the text that was streamed so far.
 *
 * Most graphs want `reply` instead. **Give the model the config that `call` gets**, and not the one of your node.
 *
 * @param call Calls the model with the config that it gets.
 * @param messagesOf Finds the messages in what `call` returns.
 * @param options How long to wait for the model after a stop.
 */
export function modelCall<T>(
  call: (config: LangGraphRunnableConfig) => Promise<T>,
  messagesOf: (result: T) => readonly BaseMessage[],
  options?: CallOptions,
): Promise<T | CutOff> {
  const work = ({ callbacks, signal }: Added) => {
    const config: LangGraphRunnableConfig = { ...mergeConfigs(getConfig(), { callbacks }), ...(signal && { signal }) };
    return within(config, () => call(config));
  };
  return listenedCall(work, messagesOf, options);
}

/** What a model needs on top of the config of its node. */
export type Added = Pick<RunnableConfig, "callbacks" | "signal">;

/** `modelCall`, for a caller that gives them to the model in its own way. */
export async function listenedCall<T>(
  call: (added: Added) => Promise<T>,
  messagesOf: (result: T) => readonly BaseMessage[],
  { stopTimeout = DEFAULT_TIMEOUT }: CallOptions = {},
): Promise<T | CutOff> {
  const outer = getConfig();
  const stop = currentStop(outer);
  if (!stop) return call({});
  if (stop.stopped) {
    await stop._shared.record(outer);
    return new CutOff(undefined);
  }
  const listener = new Listener();
  const signal = joinSignals(stop, outer?.signal);
  let started = false;
  const outcome = await stop._shared.working(outer, async () => {
    if (stop.stopped) return undefined; // `carryOn` found that the user had stopped this before the crash
    started = true;
    log("debug", "Model call started", stop._shared.about());
    return untilStopped(stop, stopTimeout, () =>
      within({ ...outer, signal }, () => call({ callbacks: [listener], signal })),
    );
  });
  if (outcome?.ok) {
    log("debug", "Model call ended", stop._shared.about({ outcome: "done" }));
    for (const { id } of messagesOf(outcome.value).flatMap(callsOf)) {
      stop._run.asked.add(id);
      stop._run.mine.add(id);
    }
    return outcome.value;
  }
  if (stop.stopped || !outcome) {
    const message = listener.textSoFar();
    if (started) log("info", "Model call cut off by a stop", stop._shared.about({ keptText: message !== undefined }));
    return new CutOff(message);
  }
  log("debug", "Model call ended", stop._shared.about({ outcome: "failed" }));
  throw outcome.error;
}

/** What you can set for `reply`. */
export interface ReplyOptions extends RepairOptions, CallOptions {}

/**
 * The model node of a custom graph. Returns what to add to the messages.
 *
 * ```ts
 * const llm = async (state: typeof MessagesAnnotation.State) => ({
 *   messages: await reply((messages, config) => model.invoke(messages, config), state.messages, { checkpointer }),
 * });
 * ```
 *
 * **Give the model the config that the function gets**, and not the one of your node.
 *
 * **Pass the messages of the state as they are.** Trim them or add a system message inside `call`, because a repair
 * saves the whole list again. The messages need LangGraph's `messagesStateReducer`.
 *
 * It repairs the conversation first, if an earlier run broke off. After a stop, what it returns has no tool calls, so
 * the usual routing ends the turn. The text so far comes straight from the model, so clean it after `reply` and not
 * inside `call`.
 *
 * @param call Calls the model with the messages and the config that it gets. Trim them or add a system message
 *   in here.
 * @param messages The messages of the state, all of them and unchanged.
 * @param options The checkpointer, and what else you can set.
 */
export async function reply(
  call: (messages: BaseMessage[], config: LangGraphRunnableConfig) => Promise<BaseMessage>,
  messages: readonly BaseMessage[],
  options: ReplyOptions = {},
): Promise<BaseMessage[]> {
  const repaired = await repair(messages, options);
  const answer = await modelCall(
    (config) => call(repaired ?? [...messages], config),
    (message) => [message],
    options,
  );
  const added: BaseMessage[] = [];
  if (answer instanceof CutOff) added.push(...(answer.message ? [answer.message] : []));
  else if (stopped() && callsOf(answer).length) added.push(...onlyText(answer));
  else added.push(answer);
  if (!added.some((m) => callsOf(m).length)) added.push(...missingNote(messages, options.notices));
  return repaired ? [new RemoveMessage({ id: REMOVE_ALL_MESSAGES }), ...repaired, ...added] : added;
}

/** What stays of a reply when none of its calls will run. So nobody asks about them either. */
export function onlyText({ text: content, id, name, ...message }: BaseMessage): AIMessage[] {
  if (!content.trim()) return [];
  const { usage_metadata } = message as Partial<AIMessage>;
  return [new AIMessage({ content, id, name, usage_metadata } as { content: string })];
}

/**
 * Runs a tool. A stop aborts the signal that `run` gets, and the run waits up to `stopTimeout` milliseconds for
 * the tool to end.
 *
 * With a `ToolNode`, use `stoppableTools` instead. This is for tool nodes that you wrote yourself:
 *
 * ```ts
 * const result = await toolCall(call, (signal) => tool.invoke(call, { ...config, signal }));
 * ```
 *
 * A tool that ignores the signal is left behind. The model reads that it may or may not have taken effect.
 *
 * @param call The tool call that the model made.
 * @param call.id Its id, which the result needs too.
 * @param call.name The name of the tool.
 * @param run Runs the tool. Pass the signal on to it.
 * @param options Other texts for the model, and how long to wait for the tool after a stop.
 */
export async function toolCall<T>(
  call: { id?: string | undefined; name: string },
  run: (signal: AbortSignal | undefined) => Promise<T>,
  options: ToolCallOptions = {},
): Promise<T | ToolMessage> {
  const { stopTimeout = DEFAULT_TIMEOUT, notices } = options;
  const outer = getConfig();
  const stop = currentStop(outer);
  const its = { id: call.id ?? "", name: call.name };
  const once = options.neverRerun?.includes(its.name) ?? false;
  const unsure = once && mayHaveRun(stop, its.id, outer);
  if (!stop) {
    if (unsure) return standIn(its, "unfinished", notices);
    if (once) await saveStart(outer);
    return run(outer?.signal);
  }
  const { asked } = stop._run;
  // If this run didn't ask for the call, an earlier one may have started it before it asked for approval.
  const notStarted = () => standIn(its, asked.has(its.id) ? "not_run" : "unfinished", notices);
  const about = (more: LogFields = {}) =>
    stop._shared.about({ tool: its.name, toolCallId: its.id || undefined, ...more });
  if (stop.stopped) {
    await stop._shared.record(outer);
    return notStarted();
  }

  const level = levelOf(stop);
  level.enter();
  const joined = joinedConfig(stop, outer);
  let started = false;
  const outcome = await stop._shared
    .working(outer, async () => {
      // Only here, because an old run that isn't dead throws `ThreadBusy` first
      if (stop.stopped || unsure) return undefined;
      // After a crash, nobody would know that this had started
      if (once && stop._shared.unsaved) throw stop._shared.unsaved.error;
      if (once && !stop._shared.saves) await saveStart(outer);
      if (stop.stopped) return undefined;
      started = true;
      log("debug", `Tool ${its.name} started`, about());
      asked.delete(its.id); // from here on, it may have had an effect. Also if somebody tries it again
      return untilStopped(stop, stopTimeout, () =>
        levels.run(new Level(stop), () => within(joined, () => run(joined.signal))),
      );
    })
    .finally(() => level.leave());

  if (!started && unsure && !stop.stopped) {
    log("info", `Tool ${its.name} may have worked before a crash, and doesn't run again`, about());
    return standIn(its, "unfinished", notices);
  }
  if (!started) return notStarted();
  const ended = (outcome: "done" | "failed" | "interrupted") =>
    log("debug", `Tool ${its.name} ended`, about({ outcome }));
  if (!outcome) {
    const message = `Tool ${its.name} didn't end in time after a stop, and was left behind. It may still be working`;
    log("warn", message, about({ stopTimeout }));
  }
  if (outcome?.ok) {
    ended("done");
    return outcome.value;
  }
  const asks = outcome && isGraphInterrupt(outcome.error);
  if (asks)
    ended("interrupted"); // it asks the user
  else if (outcome) {
    const { error } = outcome;
    if (isGraphBubbleUp(error as Error)) ended("done");
    else if (!stop.stopped) ended("failed");
    else if (isAbort(error, joined.signal)) log("info", `Tool ${its.name} cut off by a stop`, about());
    else {
      // Nobody else says it, because the model only reads that it didn't finish
      const errorType = error instanceof Error ? error.name : typeof error;
      log("warn", `Tool ${its.name} failed while it was being stopped`, about({ errorType }));
      log("debug", `The error of tool ${its.name}`, about({ errorType, err: error })); // its text can have personal data
    }
  }
  if (asks && !stop.stopped) {
    // LangGraph shows the interrupt once the tools beside this one are done. Until then a stop still counts.
    // They may only be starting. Wait in small steps, so that they get their turns even if the event loop was blocked.
    // Not until all have started: other middleware can answer a call by itself, and that one never does.
    for (let i = 0; i < 10; i++) await sleep(1);
    await Promise.race([level.idle(), stop._run.stopped]);
  }
  if (!stop.stopped && outcome) throw outcome.error;
  if (asks) {
    const earlier: ReadonlySet<string> | undefined = outer?.configurable?.[RESUME_MAP]?.[EARLIER];
    const resumed = (outcome.error as GraphInterrupt).interrupts.some(({ id }) => id && earlier?.has(id));
    return standIn(its, resumed ? "unfinished" : "waiting", notices);
  }
  if (outcome && isGraphBubbleUp(outcome.error as Error)) throw outcome.error; // LangGraph's own signals are not errors
  return standIn(its, "unfinished", notices);
}

/** Whether an earlier run may have started this call. */
function mayHaveRun(stop: Stop | undefined, id: string, config: LangGraphRunnableConfig | undefined): boolean {
  const { [RESUME_MAP]: resumes, checkpoint_ns: task = "" } = config?.configurable ?? {};
  const unsure: string | string[] | undefined = resumes?.[UNSURE];
  if (!unsure) return false;
  const isNew = stop?._run.mine.has(id) ?? false;
  if (!Array.isArray(unsure)) return unsure === ANY_CALL && stop !== undefined && !isNew;
  // A subagent goes on where it was, or starts again. If it does, its model asks for new calls
  return unsure.some((one) => task === one || (task.startsWith(`${one}|`) && !isNew));
}

/** Whether something ended because of the signal, and not by itself. Every library has an error of its own for that. */
function isAbort(error: unknown, signal: AbortSignal): boolean {
  for (let e = error; e instanceof Error; e = e.cause) {
    if (e === signal.reason || /abort/i.test(`${e.name} ${e.constructor.name}`)) return true;
  }
  return false;
}

interface Invokable {
  invoke(input: never, config?: never): Promise<unknown>;
}

/**
 * Makes tools stoppable. For the `ToolNode` of a custom graph:
 *
 * ```ts
 * new ToolNode(stoppableTools(tools))
 * ```
 *
 * @param tools The tools that you would give to the `ToolNode`.
 * @param options Other texts for the model, and how long to wait for a tool after a stop.
 */
export function stoppableTools<T extends Invokable>(tools: readonly T[], options?: ToolCallOptions): T[] {
  return tools.map((tool) =>
    withInvoke(tool, (input, config) =>
      isToolCall(input)
        ? toolCall(input, (signal) => withSignal(tool, signal).invoke(input as never, config as never), options)
        : tool.invoke(input as never, config as never),
    ),
  );
}

/** The same tool, which also listens to this signal. */
export function withSignal<T extends Invokable>(tool: T, signal: AbortSignal | undefined): T {
  const stop = currentStop();
  if (!stop) return tool;
  return withInvoke(tool, (input, config) => {
    const joined = joinedConfig(stop, config, signal);
    // A `ToolRuntime` has the config twice.
    return tool.invoke(
      input as never,
      (config?.config ? { ...joined, config: { ...config.config, ...joined } } : joined) as never,
    );
  });
}

/** Where LangGraph keeps the caller's signal, for graphs that a node or tool runs. */
const ABORT_SIGNALS = "__pregel_abort_signals";

/** The config with the stop in its signal. */
function joinedConfig(stop: Stop, config: LangGraphRunnableConfig | undefined, signal?: AbortSignal) {
  // LangGraph ignores the signal of a tool in a subagent that was started without a config. It listens to this one.
  const signals = config?.configurable?.[ABORT_SIGNALS];
  const externalAbortSignal = joinSignals(stop, signals?.externalAbortSignal);
  return {
    ...config,
    signal: joinSignals(stop, signal, config?.signal),
    configurable: { ...config?.configurable, [ABORT_SIGNALS]: { ...signals, externalAbortSignal } },
  };
}

type ToolConfig = LangGraphRunnableConfig & { config?: LangGraphRunnableConfig };

function withInvoke<T extends Invokable>(
  tool: T,
  invoke: (input: unknown, config: ToolConfig | undefined) => Promise<unknown>,
): T {
  // Reads from the tool itself, because a class can have private fields.
  return new Proxy(tool, {
    get(target, key) {
      if (key === "invoke") return invoke;
      const value = Reflect.get(target, key);
      return key !== "constructor" && typeof value === "function" ? value.bind(target) : value;
    },
  });
}

function isToolCall(input: unknown): input is { id?: string; name: string } {
  return typeof input === "object" && input !== null && "type" in input && input.type === "tool_call";
}

type Outcome<T> = { ok: true; value: T } | { ok: false; error: unknown };

/** Runs `work` to its end, or for `timeout` more after a stop. `undefined` if it had not ended by then. */
async function untilStopped<T>(stop: Stop, timeout: number, work: () => Promise<T>): Promise<Outcome<T> | undefined> {
  const outcome = (async () => work())().then(
    (value): Outcome<T> => ({ ok: true, value }),
    (error): Outcome<T> => ({ ok: false, error }),
  );
  const ended = await Promise.race([outcome, stop._run.stopped]);
  if (ended) return ended;
  const patience = new AbortController();
  return Promise.race([outcome, sleep(timeout, patience.signal)]).finally(() => patience.abort());
}

function within<T>(config: LangGraphRunnableConfig, work: () => Promise<T>): Promise<T> {
  return AsyncLocalStorageProviderSingleton.runWithConfig(config, work);
}

function sleep(ms: number, cancel?: AbortSignal): Promise<undefined> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    cancel?.addEventListener("abort", () => clearTimeout(timer), { once: true });
  });
}
