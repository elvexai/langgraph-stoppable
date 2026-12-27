/** What is wrong with a conversation after a run broke off, and how to repair it. */

import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { type BaseCheckpointSaver, getConfig } from "@langchain/langgraph";

import { log } from "./log.js";

/** The key in `additional_kwargs` of every message that this package adds, except cut-off replies. */
const MARK = "stoppable";
const NOTHING = "stoppable_nothing_";
const LOOK_BACK = 50;

type StandIn = "unfinished" | "waiting" | "not_run" | "cut_off";
/** Why this package added a message: the note about the stop, or what stands in for a missing result. */
export type Mark = "note" | StandIn;

/** What the model is told after a stop, in place of the results that are missing. */
export interface StopNotices {
  /** For a tool that was stopped while it worked. */
  unfinished: string;
  /** For a tool that waited at an interrupt when the user sent something else. */
  waiting: string;
  /** For a tool that the model had asked for, and that never started. */
  notRun: string;
  /** For a tool call that the model was still writing. */
  cutOff: string;
  /** A message at the end, which says that the user stopped the run. `null` leaves it out. */
  note: string | null;
}

/** The texts that you get if you don't choose your own. */
export const DEFAULT_NOTICES: Readonly<StopNotices> = {
  unfinished: "Stopped before it finished. It may or may not have taken effect.",
  waiting: "Not finished: it was waiting for the user's approval, and the conversation went on without it.",
  notRun: "Not run: stopped before this call started.",
  cutOff: "Not run: the arguments were cut off.",
  note: "[The user stopped you here.]",
};

/** What you can set for `repair`. */
export interface RepairOptions {
  /** The graph's own checkpointer. With it, tools that had finished keep their real result. */
  checkpointer?: BaseCheckpointSaver | undefined;
  /** Where the graph keeps its messages. `"messages"` if left out. */
  messagesKey?: string | undefined;
  /** Other texts for what the model is told after a stop. */
  notices?: Partial<StopNotices> | undefined;
}

/** A tool call that the model made. `valid` is false if its arguments couldn't be parsed. */
interface Call {
  id: string;
  name: string;
  valid: boolean;
}

/** Every call that needs a result. Providers also want one for calls with broken arguments. */
export function callsOf(message: BaseMessage | undefined): Call[] {
  if (!AIMessage.isInstance(message)) return [];
  const read = (calls: { id?: string; name?: string }[] | undefined, valid: boolean) =>
    (calls ?? []).flatMap((c) => (c.id ? [{ id: c.id, name: c.name || "unknown", valid }] : []));
  return [...read(message.tool_calls, true), ...read(message.invalid_tool_calls, false)];
}

/** The result of a call that has none of its own. */
export function standIn(
  call: { id: string; name: string },
  mark: StandIn,
  notices?: Partial<StopNotices>,
): ToolMessage {
  const all = { ...DEFAULT_NOTICES, ...notices };
  const content = {
    unfinished: all.unfinished,
    waiting: all.waiting,
    not_run: all.notRun,
    cut_off: all.cutOff,
  }[mark];
  return new ToolMessage({
    content,
    tool_call_id: call.id,
    name: call.name,
    status: "error",
    id: `stoppable_${crypto.randomUUID()}`,
    additional_kwargs: { [MARK]: mark },
  });
}

/**
 * What this package added the message for, or `undefined` if it didn't add it. For showing a stop in a UI.
 *
 * @param message A message from the state.
 */
export function markOf(message: BaseMessage): Mark | undefined {
  return message.additional_kwargs[MARK] as Mark | undefined;
}

export function noteMessage(id: string, notices?: Partial<StopNotices>): HumanMessage | undefined {
  const { note } = { ...DEFAULT_NOTICES, ...notices };
  if (note === null) return undefined;
  // A human message, because not every provider takes a system message in the middle.
  return new HumanMessage({
    content: note,
    id,
    additional_kwargs: { [MARK]: "note" },
  });
}

/** `wrapModelCall` has to return a message, also when there is no text. `afterModel` takes it out again. */
export const nothing = () => new AIMessage({ content: "", id: `${NOTHING}${crypto.randomUUID()}` });
export const isNothing = (message: BaseMessage | undefined) => message?.id?.startsWith(NOTHING) ?? false;

/**
 * Gives every tool call its result, right after it. `null` means that nothing was missing.
 *
 * An earlier run can leave calls without one: its worker was killed, it failed, or it asked something and got a new
 * message instead of resuming. With `checkpointer`, tools that had finished keep their real result. LangGraph saves
 * those, but drops them when new input arrives. That only works inside a graph.
 *
 * @param messages The messages of the state.
 * @param options The checkpointer, and what else you can set.
 */
export async function repair(messages: readonly BaseMessage[], options: RepairOptions = {}) {
  const { checkpointer, messagesKey = "messages", notices } = options;
  const turns = turnsOf(messages);
  if (!turns) return null;
  const wanted = new Set(turns.flatMap((turn) => missingIn(turn).map((c) => c.id)));
  const real = checkpointer && wanted.size ? await savedResults(wanted, checkpointer, messagesKey) : new Map();

  const missing = turns.flatMap(missingIn).length;
  log("info", "Conversation repaired", {
    threadId: getConfig()?.configurable?.thread_id,
    keptResults: real.size,
    standIns: missing - real.size,
  });

  const out: BaseMessage[] = [];
  const ids = new Set(turns.flatMap(({ message, results }) => [message, ...results.values()].map((m) => m.id)));
  const add = (message: ToolMessage, call: Call, given = message.id) => {
    // With a fixed id, it's the same message if this run breaks off too.
    let id = given ?? `stoppable_${call.id}`;
    for (let n = 2; ids.has(id); n++) id = `stoppable_${call.id}_${n}`;
    ids.add(id);
    out.push(withId(message, id));
  };
  for (const turn of turns) {
    out.push(turn.message);
    if (!missingIn(turn).length) {
      out.push(...turn.results.values());
      continue;
    }
    // No model can have read these results yet, since one was missing. So sorting them is safe, and Gemini needs it:
    // its adapter goes by position.
    for (const call of turn.calls) {
      const result = turn.results.get(call.id);
      const found = real.get(call.id);
      if (result) out.push(result);
      else if (found) add(found, call);
      else add(standIn(call, call.valid ? "unfinished" : "cut_off", notices), call, `stoppable_${call.id}`);
      if (!result) real.delete(call.id);
    }
  }
  return out;
}

/** A message, and the results of its calls. Matched by turn, because some models use the same ids in every turn. */
interface Turn {
  message: BaseMessage;
  calls: Call[];
  results: Map<string, ToolMessage>;
}

const missingIn = ({ calls, results }: Turn) => calls.filter((c) => !results.has(c.id));

/** `undefined` if every call has its result, right after it. */
function turnsOf(messages: readonly BaseMessage[]): Turn[] | undefined {
  const turns: Turn[] = [];
  const last = new Map<string, Turn>(); // who asked last for a call with this id
  let good = true;
  for (const message of messages) {
    if (isNothing(message)) {
      good = false;
      continue;
    }
    const asked = ToolMessage.isInstance(message) ? last.get(message.tool_call_id) : undefined;
    if (ToolMessage.isInstance(message) && asked && !asked.results.has(message.tool_call_id)) {
      if (asked !== turns.at(-1)) good = false;
      asked.results.set(message.tool_call_id, message);
      continue;
    }
    const turn: Turn = { message, calls: callsOf(message), results: new Map() };
    for (const call of turn.calls) last.set(call.id, turn);
    turns.push(turn);
  }
  return good && !turns.some((turn) => missingIn(turn).length) ? undefined : turns;
}

const INTERNAL = /^(__|branch:)/; // what LangGraph writes for itself

async function savedResults(ids: ReadonlySet<string>, checkpointer: BaseCheckpointSaver, messagesKey: string) {
  const found = new Map<string, ToolMessage>();
  const { thread_id, checkpoint_ns = "" } = getConfig()?.configurable ?? {};
  if (thread_id === undefined) return found;
  // The results are with the graph that this node belongs to, or with the outermost one. And with the checkpoint where
  // the tools ran. Every message that was sent since then has made newer ones, so go back until the calls aren't there
  // yet. The limit is for channels that can't be read here.
  for (const place of new Set([checkpoint_ns.split("|").slice(0, -1).join("|"), ""])) {
    const config = { configurable: { thread_id, checkpoint_ns: place } };
    for await (const saved of checkpointer.list(config, { limit: LOOK_BACK })) {
      const messages = saved.checkpoint.channel_values[messagesKey];
      if (Array.isArray(messages) && !messages.flatMap(callsOf).some((c) => ids.has(c.id))) break;
      const writes = saved.pendingWrites ?? [];
      // LangGraph also dropped what these tools changed in the state. Their results would claim that it's there.
      const changed = new Set(writes.flatMap(([id, key]) => (key === messagesKey || INTERNAL.test(key) ? [] : [id])));
      for (const [task, channel, value] of writes) {
        if (channel !== messagesKey || changed.has(task)) continue;
        for (const message of [value].flat()) {
          if (!ToolMessage.isInstance(message) || !ids.has(message.tool_call_id)) continue;
          if (!found.has(message.tool_call_id)) found.set(message.tool_call_id, message);
        }
      }
      if (found.size === ids.size) return found;
    }
  }
  return found;
}

function withId(message: ToolMessage, id: string): ToolMessage {
  if (message.id === id) return message;
  const { content, artifact, tool_call_id, name, status, metadata, additional_kwargs, response_metadata } = message;
  const fields = { content, artifact, tool_call_id, additional_kwargs, response_metadata };
  return new ToolMessage({
    ...fields,
    ...(name !== undefined && { name }),
    ...(status !== undefined && { status }),
    ...(metadata !== undefined && { metadata }),
    id,
  });
}
