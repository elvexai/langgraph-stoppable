/** A model that streams a script, and the rules that every provider has for a conversation. */

import { setTimeout as sleep } from "node:timers/promises";
import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, type BaseMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk, type ChatResult } from "@langchain/core/outputs";

export type Turn = { content: string | Block[]; calls: Call[] };
type Block = { type: "text"; text: string } | { type: "thinking"; thinking: string; signature?: string };
type Call = { id: string; name: string; args: Record<string, unknown> };

let ids = 0;
export const tc = (name: string, args: Record<string, unknown> = {}): Call => ({ id: `toolu_${++ids}`, name, args });
export const ai = (content: Turn["content"] = "", ...calls: Call[]): Turn => ({ content, calls });

interface ScriptedFields {
  /** Said one after another. The last one is repeated. */
  turns?: Turn[];
  /** Makes the next reply from the conversation so far, instead of `turns`. */
  follow?: (messages: BaseMessage[]) => Turn;
  delay?: number;
  /** Calls it just before the n-th chunk. */
  at?: [number, () => void];
  /** The first attempt breaks off after so many chunks. */
  failAfter?: number;
  /** Providers differ in whether they tell the callbacks about a chunk before they yield it, or after. */
  tellsFirst?: boolean;
  /** Tells the callbacks only the text, as Google's Interactions API does. LangGraph shows that, too. */
  tellsText?: boolean;
  /** Doesn't notice a stop while it waits, so it sends one more chunk. */
  deaf?: boolean;
}

/** Works like the real models: it listens to `signal`, and streams to the callbacks. */
export class Scripted extends BaseChatModel {
  readonly seen: BaseMessage[][] = [];
  #failAfter: number | undefined;

  constructor(readonly fields: ScriptedFields) {
    super({});
    this.#failAfter = fields.failAfter;
  }

  _llmType() {
    return "scripted";
  }

  override bindTools() {
    return this;
  }

  async _generate(messages: BaseMessage[], options: this["ParsedCallOptions"]): Promise<ChatResult> {
    let all: AIMessageChunk | undefined;
    for await (const { message } of this._streamResponseChunks(messages, options)) {
      all = all ? all.concat(message as AIMessageChunk) : (message as AIMessageChunk);
    }
    // Not `new AIMessage(all)`: LangGraph can't save a message that was made from another one.
    const { content, id, tool_calls, usage_metadata } = all as AIMessageChunk;
    const message = new AIMessage({ content, id, tool_calls, usage_metadata } as object);
    return { generations: [{ text: message.text, message }] };
  }

  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    manager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    const { turns = [], follow, delay = 0, at, tellsFirst, tellsText, deaf } = this.fields;
    this.seen.push([...messages]);
    const turn = follow ? follow(messages) : (turns[Math.min(this.seen.length, turns.length) - 1] as Turn);
    for (const [i, message] of chunksOf(turn).entries()) {
      options.signal?.throwIfAborted();
      if (at?.[0] === i) at[1]();
      await sleep(delay, undefined, options.signal && !deaf ? { signal: options.signal } : {});
      if (i === this.#failAfter) {
        this.#failAfter = undefined;
        throw new Error("the line broke");
      }
      const chunk = new ChatGenerationChunk({ message, text: message.text });
      const tell = () =>
        tellsText
          ? manager?.handleLLMNewToken(message.text)
          : manager?.handleLLMNewToken(message.text, undefined, undefined, undefined, undefined, { chunk });
      if (tellsFirst) await tell();
      yield chunk;
      if (!tellsFirst) await tell();
    }
  }
}

function chunksOf({ content, calls }: Turn): AIMessageChunk[] {
  const blocks: Block[] = typeof content === "string" ? (content ? [{ type: "text", text: content }] : []) : content;
  const words = (text: string) => text.match(/\S+\s*/g) ?? [];
  const out = blocks.flatMap((block, index): object[] => {
    if (block.type === "text") return words(block.text).map((text) => ({ content: [{ type: "text", text, index }] }));
    const signed = block.signature ? [{ type: "thinking", signature: block.signature, index }] : [];
    return [...words(block.thinking).map((thinking) => ({ type: "thinking", thinking, index })), ...signed].map(
      (part) => ({ content: [part] }),
    );
  });
  const args = calls.flatMap((call, i) => {
    const raw = JSON.stringify(call.args);
    const index = blocks.length + i;
    return [
      { content: "", tool_call_chunks: [{ name: call.name, args: raw.slice(0, 4), id: call.id, index }] },
      { content: "", tool_call_chunks: [{ args: raw.slice(4), index }] },
    ];
  });
  const usage_metadata = { input_tokens: 1, output_tokens: 1, total_tokens: 2 };
  return [...out, ...args, { content: "", usage_metadata }].map((fields) => new AIMessageChunk(fields as object));
}

/** What a provider would refuse, or `undefined`. */
export function problem(messages: readonly BaseMessage[], ordered = true): string | undefined {
  let waiting: (string | undefined)[] = [];
  const seen = new Set<string>();
  for (const m of messages) {
    if (m.type === "system") continue;
    if (m.id && seen.has(m.id)) return `there twice: ${m.id}`;
    if (m.id) seen.add(m.id);
    if (ToolMessage.isInstance(m)) {
      if (!waiting.includes(m.tool_call_id)) return "a result for no open call";
      if (ordered && waiting[0] !== m.tool_call_id) return "results out of order";
      waiting = waiting.filter((id) => id !== m.tool_call_id);
      continue;
    }
    if (waiting.length) return `${m.type} before every call was answered`;
    if (AIMessage.isInstance(m)) {
      if (!m.tool_calls?.length && !m.text.trim()) return "an empty reply";
      waiting = (m.tool_calls ?? []).map((c) => c.id);
      const blocks = Array.isArray(m.content) ? m.content : [];
      if (blocks.some((b) => b.type === "thinking" && !b.signature)) return "thinking without a signature";
    }
  }
  return waiting.length ? "unanswered at the end" : undefined;
}

export function show(messages: readonly BaseMessage[]): string {
  return messages
    .map((m) => {
      const calls = AIMessage.isInstance(m) ? (m.tool_calls ?? []).map((c) => `${c.name}#${c.id}`) : [];
      const extra = ToolMessage.isInstance(m) ? ` for #${m.tool_call_id} ${m.status}` : calls.join(" ");
      return `  ${m.type.padEnd(6)} ${JSON.stringify(m.text.slice(0, 80))} ${extra}`;
    })
    .join("\n");
}
