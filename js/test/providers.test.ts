/** The adapters of the real providers, with a fake `fetch`: what they stream is made up, and nothing leaves this machine. */

import { ChatAnthropic } from "@langchain/anthropic";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { tool } from "@langchain/core/tools";
import { ChatGoogle } from "@langchain/google";
import { MemorySaver } from "@langchain/langgraph";
import { ChatOpenAI } from "@langchain/openai";
import { createAgent, initChatModel } from "langchain";
import { DEFAULT_NOTICES, Stop } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { z } from "zod";
import { build as buildOwn } from "./examples/custom-graph.js";
import { messagesOf, type Runs, say, stopWhen } from "./helpers.js";

type Json = Record<string, unknown>;
const data = (d: Json) => `data: ${JSON.stringify(d)}\n\n`;
const event = (type: string, d: Json) => `event: ${type}\n${data({ type, ...d })}`;

const anthropic = [
  event("message_start", {
    message: {
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: "m",
      content: [],
      stop_reason: null,
      stop_sequence: null,
      usage: { input_tokens: 10, output_tokens: 1 },
    },
  }),
  event("content_block_start", { index: 0, content_block: { type: "thinking", thinking: "", signature: "" } }),
  event("content_block_delta", { index: 0, delta: { type: "thinking_delta", thinking: "Let me think" } }),
  event("content_block_delta", { index: 0, delta: { type: "signature_delta", signature: "SIG" } }),
  event("content_block_stop", { index: 0 }),
  event("content_block_start", { index: 1, content_block: { type: "text", text: "" } }),
  event("content_block_delta", { index: 1, delta: { type: "text_delta", text: "The answer " } }),
  event("content_block_delta", { index: 1, delta: { type: "text_delta", text: "is " } }),
];

const response = { id: "resp_1", object: "response", created_at: 1, status: "in_progress", model: "m", output: [] };
const said = { id: "msg_1", type: "message", role: "assistant", status: "in_progress", content: [] };
const thought = { id: "rs_1", type: "reasoning", summary: [] };
const inText = { item_id: "msg_1", output_index: 1, content_index: 0 };
const responses = [
  event("response.created", { response }),
  event("response.output_item.added", { output_index: 0, item: thought }),
  event("response.output_item.done", { output_index: 0, item: thought }),
  event("response.output_item.added", { output_index: 1, item: said }),
  event("response.content_part.added", { ...inText, part: { type: "output_text", text: "", annotations: [] } }),
  event("response.output_text.delta", { ...inText, delta: "The answer ", logprobs: [] }),
  event("response.output_text.delta", { ...inText, delta: "is ", logprobs: [] }),
];

const completion = (delta: Json) =>
  data({
    id: "chatcmpl-1",
    object: "chat.completion.chunk",
    created: 1,
    model: "m",
    choices: [{ index: 0, delta, finish_reason: null }],
  });
const completions = [
  completion({ role: "assistant", content: "" }),
  completion({ content: "The answer " }),
  completion({ content: "is " }),
];

const gemini = [{ text: "Let me think", thought: true }, { text: "The answer " }, { text: "is " }].map((part) =>
  data({ candidates: [{ content: { role: "model", parts: [part] }, index: 0 }], modelVersion: "m", responseId: "r1" }),
);

const apiKey = "none";
const PROVIDERS: [string, () => BaseChatModel | Promise<BaseChatModel>, string[]][] = [
  [
    "anthropic",
    () => new ChatAnthropic({ model: "claude-haiku-5-5", apiKey, maxTokens: 2000, thinking: { type: "adaptive" } }),
    anthropic,
  ],
  ["openai responses", () => new ChatOpenAI({ model: "gpt-6-luna", apiKey, useResponsesApi: true }), responses],
  ["openai completions", () => new ChatOpenAI({ model: "gpt-6-luna", apiKey, useResponsesApi: false }), completions],
  ["gemini", () => new ChatGoogle({ model: "gemini-4-hydrogen", apiKey }), gemini],
  ["initChatModel", () => initChatModel("anthropic:claude-haiku-5-5", { apiKey, maxTokens: 2000 }), anthropic],
];

describe("a stop in the text", () => {
  const requests: { body: string; signal: AbortSignal | undefined }[] = [];
  let events: string[] = [];

  beforeEach(() => {
    requests.length = 0;
    const encoder = new TextEncoder();
    vi.stubGlobal("fetch", async (input: string | URL | Request, init?: RequestInit) => {
      const request = input instanceof Request ? input : undefined;
      const signal = init?.signal ?? request?.signal;
      requests.push({ body: init?.body ? String(init.body) : ((await request?.text()) ?? ""), signal });
      const body = new ReadableStream({
        start(controller) {
          for (const e of events) controller.enqueue(encoder.encode(e));
          // and then nothing more, until somebody hangs up
          signal?.addEventListener("abort", () => controller.error(signal.reason));
        },
      });
      return new Response(body, { headers: { "content-type": "text/event-stream" } });
    });
  });
  afterEach(() => vi.unstubAllGlobals());

  const look = tool(async () => "", { name: "look", description: "l", schema: z.object({}) });

  describe.each(PROVIDERS)("%s", (_, make, script) => {
    test.each(["agent", "own graph"])("%s", async (kind) => {
      events = script;
      const checkpointer = new MemorySaver();
      const model = await make();
      const middleware = [stoppableMiddleware({ checkpointer })];
      const graph = (kind === "agent"
        ? createAgent({ model, tools: [look], middleware, checkpointer })
        : buildOwn(model as Parameters<typeof buildOwn>[0], [look], checkpointer)) as unknown as Runs;
      const started = Date.now();
      await stopWhen(graph, (m) => m.text.includes("is"));
      expect(Date.now() - started, "it didn't have to be left behind").toBeLessThan(2000);
      expect(requests).toHaveLength(1);
      expect(requests[0]?.signal?.aborted, "the request was ended").toBe(true);
      expect((await messagesOf(graph)).map((m) => m.text)).toEqual(["hi", "The answer is ", DEFAULT_NOTICES.note]);

      await stopWhen(graph, (m) => m.text.includes("is"), new Stop());
      const sent = requests[1]?.body ?? "";
      expect(sent).toContain("The answer is");
      expect(sent).toContain(DEFAULT_NOTICES.note);
      expect(sent, "half a thought").not.toContain("Let me think");
      expect(sent, "the id of an unfinished reply").not.toMatch(/"(msg_1|rs_1|resp_1)"/);
      expect(sent).toContain(say().messages[0]?.text);
    });
  });
});
