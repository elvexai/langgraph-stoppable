/**
 * The real providers. They must accept the conversation after a stop at the moments that matter.
 *
 *     npm run test:integration     # costs money: at most about $2.50 a run
 *
 * The keys are in .env.sample. A provider without a key is skipped, but fails in CI. With `npm test`, only a fake model
 * runs, which tests the scenarios themselves.
 */

import { readFileSync } from "node:fs";
import { setTimeout as sleep } from "node:timers/promises";
import { ChatAnthropic } from "@langchain/anthropic";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { ChatGoogle } from "@langchain/google";
import { interrupt, MemorySaver } from "@langchain/langgraph";
import { ChatOpenAI, type ChatOpenAIFields } from "@langchain/openai";
import { createAgent } from "langchain";
import { markOf, openInterrupts, resume, Stop } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { describe, expect, test } from "vitest";
import { z } from "zod";
import { ai, problem, Scripted, type Turn, tc } from "./fakes.js";
import { type Runs, until } from "./helpers.js";
import { Usage } from "./usage.js";

const { env } = process;
const INTEGRATION = env.MODE === "integration"; // from `vitest --mode`
const CONFIG = { configurable: { thread_id: "1" }, recursionLimit: 12 };
const LIMIT = 3000; // tokens per reply, so that a run can't get expensive
const TIMEOUT = 120_000;

// scripts/models.py keeps this up to date
const MODELS: Record<string, { model: string }> = JSON.parse(
  readFileSync(new URL("../../scripts/models.json", import.meta.url), "utf8"),
);
/** The model for one of the providers below. */
function named(provider: string): string {
  const lab = provider.split("-")[0] as string;
  return env[`STOPPABLE_${lab.toUpperCase()}_MODEL`] || ((MODELS[provider] ?? MODELS[lab])?.model as string);
}

const openai = (options: ChatOpenAIFields) =>
  new ChatOpenAI({
    model: named("openai"),
    maxTokens: LIMIT,
    apiKey: env.OPENAI_API_KEY ?? "none",
    ...options,
  });
const THINKS: ChatOpenAIFields = { useResponsesApi: true, reasoning: { effort: "low", summary: "auto" } };

// Gets the callbacks right away: ChatOpenAI forgets later ones when it gets tools
type Make = (callbacks: Usage[]) => BaseChatModel;
const PROVIDERS: Record<string, [key: string, make: Make]> = {
  anthropic: [
    "ANTHROPIC_API_KEY",
    (callbacks) =>
      new ChatAnthropic({
        callbacks,
        model: named("anthropic"),
        maxTokens: LIMIT,
        thinking: { type: "adaptive" },
        apiKey: env.ANTHROPIC_API_KEY ?? "none",
      }),
  ],
  "openai-responses": ["OPENAI_API_KEY", (callbacks) => openai({ ...THINKS, callbacks })],
  // doesn't store the replies, and asks for the encrypted thoughts instead
  "openai-not-stored": ["OPENAI_API_KEY", (callbacks) => openai({ ...THINKS, zdrEnabled: true, callbacks })],
  "openai-completions": [
    "OPENAI_API_KEY",
    (callbacks) =>
      openai({
        model: named("openai-completions"),
        useResponsesApi: false,
        reasoning: { effort: "none" },
        callbacks,
      }),
  ],
  gemini: [
    "GEMINI_API_KEY",
    (callbacks) =>
      new ChatGoogle({
        callbacks,
        model: named("gemini"),
        maxOutputTokens: LIMIT,
        thinkingLevel: "LOW", // the adapter ignores `thinkingConfig`
        apiKey: env.GEMINI_API_KEY ?? "none",
      }),
  ],
};

const place = z.object({ place: z.string() });
const look = tool(async ({ place }) => `There is a red ball in the ${place}.`, {
  name: "look",
  description: "Look what is in a place.",
  schema: place,
});
const remove = tool(
  async (_, { signal }) => {
    await sleep(60_000, undefined, { signal });
    return "Deleted.";
  },
  { name: "delete", description: "Delete everything in a place. This takes a minute.", schema: place },
);
const pay = tool(
  async ({ amount }) => (interrupt(amount) === "yes" ? `Paid ${amount}.` : `The user said no to ${amount}.`),
  {
    name: "pay",
    description: "Pay an amount. The user is asked first, so call it right away.",
    schema: z.object({ amount: z.number() }),
  },
);

/** Stops when `when` is true, for a token that was streamed or a tool that was called. */
interface Moment {
  prompt: string;
  /** Gets the token, and all text so far. */
  when: (token: BaseMessage, text: string) => boolean;
  fake: Turn[];
}

const WORDS = Array.from({ length: 60 }, (_, i) => `word${i}`).join(" ");
const looks = () => ai("", tc("look", { place: "kitchen" }));
const MOMENTS: Record<string, Moment> = {
  "at once": { prompt: "Think well, then write a poem about the sea.", when: () => true, fake: [ai(WORDS)] },
  "in the text": {
    prompt: "Write a story of 300 words about a ball.",
    when: (_, text) => text.length > 60,
    fake: [ai(WORDS)],
  },
  "in a call": {
    prompt: "Use the look tool on the kitchen right away.",
    // Gemini's adapter only has whole calls, and no chunks of them
    when: (token) => AIMessageChunk.isInstance(token) && !!(token.tool_call_chunks?.length || token.tool_calls?.length),
    fake: [looks(), ai(WORDS)],
  },
  "after a tool": {
    prompt: "Use the look tool on the kitchen, and then write 200 words about what is there.",
    when: (token) => token.type === "tool",
    fake: [looks(), ai(WORDS)],
  },
  "in the text after a tool": {
    prompt: "Say nothing yet and use the look tool on the kitchen. Then write 300 words about what is there.",
    when: (_, text) => text.includes("ball") && text.length > 60,
    fake: [looks(), ai(`The red ball is ${WORDS}`)],
  },
};

function build(name: string, make: Make | undefined, ...turns: Turn[]): Runs {
  const model = make ? make([new Usage(name, named(name))]) : new Scripted({ turns: [...turns, ai("yes")], delay: 1 });
  const checkpointer = new MemorySaver();
  const middleware = [stoppableMiddleware({ checkpointer })];
  return createAgent({ model, tools: [look, remove, pay], middleware, checkpointer }) as unknown as Runs;
}

/** Gives the text that was on the screen. */
async function run(graph: Runs, input: unknown, when?: Moment["when"]): Promise<string> {
  const control = new Stop();
  let text = "";
  const messages = typeof input === "string" ? { messages: [new HumanMessage(input)] } : input;
  for await (const part of await graph.stream(messages, { ...CONFIG, control, streamMode: "messages" })) {
    const [token] = part as [BaseMessage];
    if (AIMessageChunk.isInstance(token)) text += token.text;
    if (!control.stopped && when?.(token, text)) control.stop();
  }
  return text;
}

const saved = async (graph: Runs): Promise<BaseMessage[]> => (await graph.getState(CONFIG)).values.messages;

/** The next message works. Gives the conversation before it. */
async function goesOn(graph: Runs, name: string): Promise<BaseMessage[]> {
  const before = await saved(graph);
  const wrong = problem(before);
  if (!(name === "gemini" && wrong?.includes("signature"))) expect(wrong).toBeUndefined();
  expect(await run(graph, "Don't use any tools now. Just answer with the word yes.")).not.toBe("");
  return before;
}

test.each(Object.entries(PROVIDERS))("%s: the client can be made, and its tokens are counted", (name, [, make]) => {
  const usage = new Usage(name, named(name));
  const bound = make([usage]).bindTools?.([look, remove, pay]) as { bound?: BaseChatModel } & BaseChatModel;
  expect((bound.bound ?? bound).callbacks).toContain(usage);
});

const all: [string, Make | undefined, boolean][] = [
  ["fake", undefined, false],
  ...Object.entries(PROVIDERS).map(([name, [key, make]]): [string, Make, boolean] => [
    name,
    make,
    !INTEGRATION || !(env[key] || env.CI),
  ]),
];

for (const [name, make, off] of all) {
  describe.skipIf(off).concurrent(name, { timeout: TIMEOUT }, () => {
    test.each(Object.entries(MOMENTS))("stop %s", async (_, { prompt, when, fake }) => {
      const graph = build(name, make, ...fake);
      const seen = await run(graph, prompt, when);
      const before = await goesOn(graph, name);
      expect(markOf(before.at(-1)!), "the model was done before the stop").toBe("note");
      const said = before.filter((m) => AIMessage.isInstance(m)).map((m) => m.text);
      expect(said.join("").replace(/\s/g, ""), "the conversation has what was on the screen").toBe(
        seen.replace(/\s/g, ""),
      );
    });

    test("stop beside a finished tool", async ({ skip }) => {
      const graph = build(name, make, ai("", tc("look", { place: "kitchen" }), tc("delete", { place: "garage" })));
      const prompt = "In one go, call the look tool on the kitchen and the delete tool on the garage, in parallel.";
      const control = new Stop();
      let started = false;
      const clicking = until(() => started, TIMEOUT / 3)
        .then(() => sleep(200))
        .then(() => control.stop());
      const input = { messages: [new HumanMessage(prompt)] };
      for await (const part of await graph.stream(input, { ...CONFIG, control, streamMode: "tasks" })) {
        const task = part as { name: string; input?: unknown };
        if (task.name === "tools" && "input" in task) started = true;
      }
      await clicking;
      const before = await goesOn(graph, name);
      const results = new Map(before.filter((m) => m.type === "tool").map((m) => [m.name, m]));
      if (!results.has("look") || !results.has("delete")) skip("the model didn't call both at once");
      expect(results.get("look")?.text).toContain("red ball");
      expect(markOf(results.get("delete")!)).toBe("unfinished");
    });

    test("approvals", async ({ skip }) => {
      const graph = build(name, make, ai("", tc("pay", { amount: 11 }), tc("pay", { amount: 22 })), ai("done"));
      await run(graph, "In one go, call the pay tool twice, in parallel: for 11 and for 22.");
      const open = new Map((await openInterrupts<number>(graph, CONFIG)).map((q) => [q.value, q.id]));
      if (!open.has(11) || !open.has(22)) skip("the model didn't call both at once");
      await run(graph, await resume(graph, { [open.get(22)!]: "yes" }, CONFIG));
      expect((await openInterrupts(graph, CONFIG)).map((q) => q.value)).toEqual([11]);
      await run(graph, "Don't pay anything now. Just answer with the word yes."); // instead of the other yes
      const results = (await goesOn(graph, name)).filter((m) => m.type === "tool").map((m) => m.text);
      expect(results).toContain("Paid 22.");
      expect(results).not.toContain("Paid 11.");
    });
  });
}
