/** What reviews found: small situations that the other tests didn't have. */

import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { RunnableLambda } from "@langchain/core/runnables";
import { StructuredTool, tool } from "@langchain/core/tools";
import {
  Annotation,
  Command,
  END,
  interrupt,
  MemorySaver,
  MessagesAnnotation,
  messagesStateReducer,
  Send,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { createAgent, toolRetryMiddleware } from "langchain";
import { DEFAULT_NOTICES, markOf, repair, reply, Stop, stoppableTools, toolCall } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { expect, test } from "vitest";
import { z } from "zod";
import { ai, problem, Scripted, tc } from "./fakes.js";
import { CONFIG, messagesOf, type Runs, SLOW, say, stopWhen } from "./helpers.js";

type State = typeof MessagesAnnotation.State;
type Node = (state: State) => Promise<object>;

function graphOf(first: Node, second: Node = async () => ({})): Runs {
  return new StateGraph(MessagesAnnotation)
    .addNode("first", first)
    .addNode("second", second)
    .addEdge(START, "first")
    .addEdge("first", "second")
    .addEdge("second", END)
    .compile({ checkpointer: new MemorySaver() }) as unknown as Runs;
}

async function send(graph: Runs, text = "hi", control = new Stop()) {
  await graph.invoke(say(text), { ...CONFIG, control });
  return messagesOf(graph);
}

const none = z.object({});
const ask = tool(async () => interrupt("?") as string, { name: "ask", schema: none });
const results = (messages: BaseMessage[]) => messages.filter((m) => m.type === "tool").map((m) => m.text);

test("a result whose state was lost", async () => {
  // `createAgent` keeps the fields of middleware itself. All others are lost.
  const checkpointer = new MemorySaver();
  const write = tool(
    async (_, config) => {
      const message = new ToolMessage({ content: "Wrote it", tool_call_id: config.toolCall?.id ?? "" });
      return new Command({ update: { files: "hello", messages: [message] } });
    },
    { name: "write", schema: none },
  );
  const model = new Scripted({ turns: [ai("", tc("write"), tc("ask")), ai("ok")] });
  const graph = new StateGraph(Annotation.Root({ ...MessagesAnnotation.spec, files: Annotation<string>() }))
    .addNode("llm", async ({ messages }) => ({
      messages: await reply((m, c) => model.invoke(m, c), messages, { checkpointer }),
    }))
    .addNode("tools", new ToolNode(stoppableTools([write, ask])))
    .addEdge(START, "llm")
    .addEdge("tools", "llm")
    .addConditionalEdges("llm", ({ messages }) => {
      const calls = (messages.at(-1) as AIMessage).tool_calls ?? [];
      return calls.length ? calls.map((call) => new Send("tools", { lg_tool_call: call })) : END;
    })
    .compile({ checkpointer }) as unknown as Runs;
  await send(graph);
  const messages = await send(graph, "never mind");
  expect((await graph.getState(CONFIG)).values.files, "if it's there, we can keep the result").toBeUndefined();
  expect(results(messages)).toEqual([DEFAULT_NOTICES.unfinished, DEFAULT_NOTICES.unfinished]);
});

test("a sequence as the model", async () => {
  const model = RunnableLambda.from((x: unknown) => x).pipe(new Scripted({ turns: [ai(SLOW)], delay: 10 }));
  const graph = createAgent({
    model: model as never,
    tools: [ask],
    middleware: [stoppableMiddleware()],
    checkpointer: new MemorySaver(),
  }) as unknown as Runs;
  let shown = "";
  await stopWhen(graph, (m) => {
    shown += m.text;
    return shown.includes("two");
  });
  const messages = await messagesOf(graph);
  expect(messages.map(markOf)).toEqual([undefined, undefined, "note"]);
  expect(messages[1]?.text).toContain("two");
  expect(messages[1]?.text).not.toContain("eight");
});

test("an agent in a node has a note of its own", async () => {
  const control = new Stop();
  const model = new Scripted({ turns: [ai(SLOW)], delay: 10, at: [3, () => control.stop()] });
  const inner = createAgent({ model, tools: [], middleware: [stoppableMiddleware()] });
  let inside: BaseMessage[] = [];
  const research: Node = async () => {
    inside = ((await inner.invoke(say("sub task") as never)) as unknown as State).messages;
    return {};
  };
  const done = new Scripted({ turns: [ai("done")] });
  const llm: Node = async ({ messages }) => ({ messages: await reply((m, c) => done.invoke(m, c), messages) });
  const messages = await send(graphOf(research, llm), "hi", control);
  expect(messages.map(markOf)).toEqual([undefined, "note"]);
  expect(markOf(inside.at(-1)!)).toBe("note");
});

test.each(["", "I will pay"])("reply has no calls after a stop: %j", async (text) => {
  const stop = new Stop();
  const llm: Node = async ({ messages }) => ({
    messages: await reply(async () => {
      stop.stop(); // just as the reply is complete
      return new AIMessage({ content: text, tool_calls: [{ id: "1", name: "pay", args: {} }] });
    }, messages),
  });
  const messages = await send(graphOf(llm), "hi", stop);
  expect(messages.map((m) => m.text)).toEqual(["hi", ...(text ? [text] : []), DEFAULT_NOTICES.note]);
  expect(messages.flatMap((m) => (m as AIMessage).tool_calls ?? [])).toEqual([]);
});

test("words of a hidden model", async () => {
  const hidden = new Scripted({ turns: [ai("SECRET")] });
  const control = new Stop();
  const model = new Scripted({ turns: [ai("the answer")], delay: 20, at: [0, () => control.stop()] });
  const llm: Node = async ({ messages }) => ({
    messages: await reply(
      async (m, config) => model.invoke([await hidden.invoke(m, { ...config, tags: ["nostream"] })], config),
      messages,
    ),
  });
  const messages = await send(graphOf(llm), "hi", control);
  expect(messages.map((m) => m.text)).toEqual(["hi", DEFAULT_NOTICES.note]);
});

test("ids that every turn uses again", async () => {
  const human = (text: string) => new HumanMessage(text);
  const asks = () => new AIMessage({ content: "", tool_calls: [{ id: "call_0", name: "x", args: {} }] });
  const result = (content: string) => new ToolMessage({ content, tool_call_id: "call_0" });
  const fine = [human("1"), asks(), result("a"), human("2"), asks(), result("b")];
  expect(await repair(fine)).toBeNull();
  const both = (await repair([human("1"), asks(), human("2"), asks(), human("3")])) as BaseMessage[];
  expect(both.map((m) => m.type)).toEqual(["human", "ai", "tool", "human", "ai", "tool", "human"]);
  expect(new Set(both.filter((m) => m.type === "tool").map((m) => m.id)).size).toBe(2);
  expect(await repair(both)).toBeNull();
  expect(results((await repair([...fine.slice(0, 5), human("3")])) ?? [])).toEqual(["a", DEFAULT_NOTICES.unfinished]);
});

test("a result that isn't beside its call", async () => {
  const call = new AIMessage({ content: "", tool_calls: [{ id: "1", name: "x", args: {} }] });
  const result = new ToolMessage({ content: "late", tool_call_id: "1" });
  const repaired = (await repair([call, new HumanMessage("hi"), result])) as BaseMessage[];
  expect(repaired.map((m) => m.type)).toEqual(["ai", "tool", "human"]);
  expect(problem(repaired)).toBeUndefined();
});

test("a stop while a retry waits", async () => {
  const stop = new Stop();
  let paid = 0;
  const pay = tool(
    async () => {
      paid += 1;
      setTimeout(() => stop.stop(), 10);
      throw new Error("no answer from the bank");
    },
    { name: "pay", schema: none },
  );
  const middleware = [toolRetryMiddleware({ maxRetries: 2, initialDelayMs: 60, jitter: false }), stoppableMiddleware()];
  const model = new Scripted({ turns: [ai("", tc("pay")), ai("fine")] });
  const graph = createAgent({ model, tools: [pay], middleware, checkpointer: new MemorySaver() });
  const messages = await send(graph as unknown as Runs, "hi", stop);
  expect(paid).toBe(1);
  expect(results(messages)).toEqual([DEFAULT_NOTICES.unfinished]);
});

test("a tool with private fields", async () => {
  class Private extends StructuredTool {
    #about = "secret";
    name = "private";
    schema = none;
    get description() {
      return this.#about;
    }
    async _call() {
      return this.#about;
    }
  }
  const [wrapped] = stoppableTools([new Private()]) as [Private];
  expect(wrapped.description).toBe("secret");
  expect(wrapped).toBeInstanceOf(Private);
});

test("a tool that fails at once", async () => {
  const stop = new Stop();
  const node: Node = async () => {
    const run = () => {
      stop.stop();
      throw new Error("at once");
    };
    return { messages: [await toolCall({ id: "1", name: "x" }, run)] };
  };
  const messages = await send(graphOf(node), "hi", stop);
  expect(results(messages)).toEqual([DEFAULT_NOTICES.unfinished]);
});

test("real results under another key", async () => {
  // Each call in a task of its own, in a state that calls its messages something else.
  const State = Annotation.Root({ chat: Annotation<BaseMessage[]>({ reducer: messagesStateReducer }) });
  const checkpointer = new MemorySaver();
  const model = new Scripted({ turns: [ai("", tc("fast"), tc("ask")), ai("ok")] });
  const graph = new StateGraph(State)
    .addNode("llm", async ({ chat }) => ({
      chat: await reply((m, c) => model.invoke(m, c), chat, { checkpointer, messagesKey: "chat" }),
    }))
    .addNode("work", async (call: unknown) => {
      const { id, name } = call as { id: string; name: string };
      const content = name === "fast" ? "the real result" : interrupt("?");
      return { chat: [new ToolMessage({ content, tool_call_id: id })] };
    })
    .addEdge(START, "llm")
    .addConditionalEdges(
      "llm",
      ({ chat }) => {
        const calls = (chat.at(-1) as AIMessage).tool_calls ?? [];
        return calls.length ? calls.map((call) => new Send("work", call)) : END;
      },
      ["work", END],
    )
    .addEdge("work", "llm")
    .compile({ checkpointer });
  for (const text of ["go", "never mind"]) {
    await graph.invoke({ chat: [new HumanMessage(text)] }, { ...CONFIG, control: new Stop() } as never);
  }
  const { chat } = (await graph.getState(CONFIG)).values as typeof State.State;
  const real = chat.filter((m) => m instanceof ToolMessage).map((m) => m.text);
  expect(real).toEqual(["the real result", DEFAULT_NOTICES.unfinished]);
});
