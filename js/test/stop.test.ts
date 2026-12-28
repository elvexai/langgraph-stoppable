/** Stopping, one situation at a time. `random.test.ts` mixes them. */

import { setTimeout as sleep } from "node:timers/promises";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { DynamicStructuredTool, tool } from "@langchain/core/tools";
import {
  Command,
  END,
  interrupt,
  type LangGraphRunnableConfig,
  MemorySaver,
  MessagesAnnotation,
  ParentCommand,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import { createDeepAgent } from "deepagents";
import { type AgentMiddleware, createAgent, createMiddleware, humanInTheLoopMiddleware } from "langchain";
import {
  currentStop,
  DEFAULT_NOTICES,
  markOf,
  modelCall,
  openInterrupts,
  repair,
  reply,
  resume,
  Stop,
  stoppableTools,
  stopped,
  toolCall,
} from "langgraph-stoppable";
import { deepagentsMiddleware, stoppableMiddleware } from "langgraph-stoppable/middleware";
import { beforeEach, describe, expect, test } from "vitest";
import { z } from "zod";
import { nothing } from "../src/messages.js";
import { ai, problem, Scripted, tc } from "./fakes.js";
import { agent, CONFIG, messagesOf, type Runs, SLOW, say, stopWhen, until } from "./helpers.js";

const NOTE = DEFAULT_NOTICES.note as string;
const texts = (messages: BaseMessage[]) => messages.map((m) => m.text);
const types = (messages: BaseMessage[]) => messages.map((m) => m.type);

describe("the reply", () => {
  test.each([{ tellsFirst: true }, { tellsFirst: false }, { tellsText: true }])(
    "keeps the text and goes on (%o)",
    async (how) => {
      const checkpointer = new MemorySaver();
      const model = new Scripted({ turns: [ai(SLOW), ai("fine")], delay: 2, ...how });
      const graph = createAgent({
        model,
        tools: [],
        middleware: [stoppableMiddleware({ checkpointer })],
        checkpointer,
      });
      let shown = "";
      const control = new Stop();
      for await (const [token] of await graph.stream(say(), {
        ...CONFIG,
        control,
        streamMode: "messages",
      } as { streamMode: "messages" })) {
        if (token.type === "ai") shown += token.text;
        if (token.text.includes("three")) control.stop();
      }
      const [human, cut, note] = (await messagesOf(graph as unknown as Runs)) as [
        BaseMessage,
        BaseMessage,
        BaseMessage,
      ];
      expect(cut.text).toBe(shown);
      expect(cut.text).toMatch(/^one two three/);
      expect(cut.text).not.toContain("eight");
      expect([markOf(human), markOf(cut), markOf(note)]).toEqual([undefined, undefined, "note"]);
      expect((await (graph as unknown as Runs).getState(CONFIG)).tasks).toEqual([]);
      await graph.invoke(say("and now?"), CONFIG);
      expect(texts(model.seen[1]!)).toEqual(["hi", cut.text, NOTE, "and now?"]);
    },
  );

  test("keeps the last words that come after the stop, if people still see them", async () => {
    const checkpointer = new MemorySaver();
    const model = new Scripted({ turns: [ai(SLOW)], delay: 5, tellsFirst: true, deaf: true });
    const slow = createMiddleware({ name: "Slow", afterAgent: () => sleep(30).then(() => undefined) });
    const middleware = [slow, stoppableMiddleware({ checkpointer })];
    const graph = createAgent({ model, tools: [], middleware, checkpointer }) as unknown as Runs;
    const heard: string[] = [];
    const control = new Stop();
    for await (const part of await graph.stream(say(), { ...CONFIG, control, streamMode: "messages" })) {
      const [token] = part as [BaseMessage];
      if (token.type === "ai") heard.push(token.text);
      if (token.text.includes("three")) control.stop();
    }
    expect(heard.join("")).toContain("four");
    expect((await messagesOf(graph))[1]?.text).toBe(heard.join(""));
  });

  test("drops an unfinished thought", async () => {
    const thinking = { type: "thinking", thinking: "hmm let me see", signature: "S" } as const;
    const { graph } = agent([ai([thinking, { type: "text", text: SLOW }])]);
    await stopWhen(graph, (m) => m.text.includes("two"));
    const cut = (await messagesOf(graph))[1]!;
    expect(cut.content).toMatch(/^one two/);
  });

  test("before any text", async () => {
    const { graph } = agent([ai([{ type: "thinking", thinking: SLOW, signature: "S" }]), ai("fine")]);
    await stopWhen(graph, () => true);
    expect(texts(await messagesOf(graph))).toEqual(["hi", NOTE]);
    await graph.invoke(say("go on"), CONFIG);
    expect(texts(await messagesOf(graph))).toEqual(["hi", NOTE, "go on", "fine"]);
  });

  test("stopped before the run starts", async () => {
    let wrapped = 0;
    const count = createMiddleware({
      name: "Count",
      wrapModelCall: (request, handler) => {
        wrapped += 1;
        return handler(request);
      },
    });
    const { model, graph } = agent([ai("never")], [], { before: [count] });
    const control = new Stop();
    control.stop();
    control.stop();
    await graph.invoke(say(), { ...CONFIG, control });
    expect(wrapped, "nobody else sees a model call either").toBe(0);
    expect(model.seen).toEqual([]);
    expect(texts(await messagesOf(graph))).toEqual(["hi", NOTE]);
  });

  test("after the run", async () => {
    const { graph } = agent([ai("done")]);
    const control = new Stop();
    await graph.invoke(say(), { ...CONFIG, control });
    control.stop();
    expect(texts(await messagesOf(graph))).toEqual(["hi", "done"]);
  });

  test("only the last attempt counts", async () => {
    const retry = createMiddleware({
      name: "Retry",
      wrapModelCall: async (request, handler) => {
        try {
          return await handler(request);
        } catch {
          return handler(request);
        }
      },
    });
    const checkpointer = new MemorySaver();
    const model = new Scripted({ turns: [ai("wrong wrong wrong wrong"), ai(SLOW)], delay: 2, failAfter: 2 });
    // last in the list would give every attempt a listener of its own
    const middleware = [stoppableMiddleware({ checkpointer }), retry];
    const graph = createAgent({ model, tools: [], middleware, checkpointer }) as unknown as Runs;
    await stopWhen(graph, (m) => m.text.includes("three"));
    expect((await messagesOf(graph))[1]?.text).toMatch(/^one two three/);
  });

  test("changes nothing without a stop", async () => {
    const turns = [ai("look", tc("quick", { n: "1" })), ai("done")];
    const quick = tool(async ({ n }) => n, { name: "quick", schema: z.object({ n: z.string() }) });
    const read = ({ messages }: { messages: BaseMessage[] }) => messages.map((m) => [m.type, m.text]);
    const plain = createAgent({ model: new Scripted({ turns }), tools: [quick] });
    const expected = read(await plain.invoke(say()));
    for (const options of [{}, { control: new Stop() }]) {
      const { graph } = agent(turns, [quick]);
      expect(read((await graph.invoke(say(), { ...CONFIG, ...options })) as never)).toEqual(expected);
    }
  });

  test("a real error of the model stays an error", async () => {
    const model = new Scripted({ turns: [ai(SLOW)], failAfter: 2 });
    const graph = createAgent({ model, tools: [], middleware: [stoppableMiddleware()] });
    await expect(graph.invoke(say(), { control: new Stop() } as object)).rejects.toThrow("the line broke");
  });

  test("callbacks and a signal that the model was bound to still work", async () => {
    const heard: string[] = [];
    const callbacks = [{ handleLLMNewToken: (token: string) => void heard.push(token) }];
    const model = new Scripted({ turns: [ai(SLOW)], delay: 2 });
    const graph = createAgent({
      model: model.withConfig({ callbacks }) as never,
      tools: [],
      middleware: [stoppableMiddleware()],
    });
    for await (const _ of await graph.stream(say(), { control: new Stop(), streamMode: "messages" } as object));
    expect(heard.join("")).toBe(SLOW);
  });

  test("own notices", async () => {
    const { graph } = agent([ai(SLOW)], [], { notices: { note: null } });
    await stopWhen(graph, (m) => m.text.includes("two"));
    expect(types(await messagesOf(graph))).toEqual(["human", "ai"]);
  });
});

describe("other middleware", () => {
  test("last in the list lets others clean the text", async () => {
    const clean = createMiddleware({
      name: "Clean",
      wrapModelCall: async (request, handler) => {
        const { id, text } = (await handler(request)) as AIMessage;
        return new AIMessage({ content: text.replace("one", "***"), id: id as string });
      },
    });
    const { graph } = agent([ai(SLOW)], [], { before: [clean] });
    await stopWhen(graph, (m) => m.text.includes("three"));
    expect((await messagesOf(graph))[1]?.text).toMatch(/^\*\*\* two/);
  });

  test("still sees the text after the model", async () => {
    const seen: string[] = [];
    const look = createMiddleware({
      name: "Look",
      afterModel: ({ messages }) => {
        seen.push(messages.at(-1)!.text);
        return undefined;
      },
    });
    const { graph } = agent([ai(SLOW)], [], { before: [look] });
    await stopWhen(graph, (m) => m.text.includes("three"));
    expect(seen).toEqual([(await messagesOf(graph))[1]?.text]);
  });

  test("nobody asks for approval after a stop", async () => {
    let slowNode = 0;
    const slow = createMiddleware({
      name: "Slow",
      afterModel: async () => {
        slowNode += 1;
        await sleep(30);
        return undefined;
      },
    });
    for (const text of ["", "look"]) {
      const ran: string[] = [];
      const fast = tool(async () => void ran.push("fast"), { name: "fast", schema: z.object({}) });
      const checkpointer = new MemorySaver();
      const graph = createAgent({
        model: new Scripted({ turns: [ai(text, tc("fast"))] }),
        tools: [fast],
        // afterModel runs from the last to the first
        middleware: [
          humanInTheLoopMiddleware({ interruptOn: { fast: true } }),
          stoppableMiddleware({ checkpointer }),
          slow,
        ],
        checkpointer,
      }) as unknown as Runs;
      slowNode = 0;
      await stopOnce(graph, () => slowNode > 0);
      expect((await graph.getState(CONFIG)).tasks).toEqual([]);
      const messages = await messagesOf(graph);
      expect(ran).toEqual([]);
      expect(problem(messages)).toBeUndefined();
      expect(types(messages)).toEqual(text ? ["human", "ai", "human"] : ["human", "human"]);
      expect(markOf(messages.at(-1)!)).toBe("note");
    }
  });

  test("nobody asks about an older reply when there is no new one", async () => {
    const fast = tool(async () => "done", { name: "fast", schema: z.object({}) });
    const thinks = ai([{ type: "thinking", thinking: SLOW, signature: "S" }]);
    const approval = humanInTheLoopMiddleware({ interruptOn: { fast: true } }) as AgentMiddleware;
    const { graph } = agent([ai("look", tc("fast")), thinks], [fast], { before: [approval] });
    await graph.invoke(say(), { ...CONFIG, control: new Stop() });
    const [pending] = await openInterrupts(graph, CONFIG);
    const command = await resume(graph, { [pending!.id]: { decisions: [{ type: "approve" }] } }, CONFIG);
    const control = new Stop();
    for await (const part of await graph.stream(command, { ...CONFIG, control, streamMode: "messages" })) {
      if ((part as [BaseMessage])[0].type === "ai") control.stop();
    }
    expect((await graph.getState(CONFIG)).tasks).toEqual([]);
    expect(texts(await messagesOf(graph))).toEqual(["hi", "look", "done", NOTE]);
  });

  test("a structured response doesn't loop after a stop", async () => {
    const checkpointer = new MemorySaver();
    const model = new Scripted({ turns: [ai([{ type: "thinking", thinking: SLOW, signature: "S" }])], delay: 2 });
    const responseFormat = z.object({ answer: z.string() });
    const middleware = [stoppableMiddleware({ checkpointer })];
    const graph = createAgent({ model, tools: [], middleware, checkpointer, responseFormat }) as unknown as Runs;
    await stopWhen(graph, () => true);
    expect(texts(await messagesOf(graph))).toEqual(["hi", NOTE]);
    expect(model.seen).toHaveLength(1);
  });
});

async function stopOnce(graph: Runs, condition: () => boolean): Promise<void> {
  const control = new Stop();
  const run = graph.invoke(say(), { ...CONFIG, control });
  await until(condition);
  await sleep(10);
  control.stop();
  await run;
}

describe("tools", () => {
  const log: string[] = [];
  beforeEach(() => void log.splice(0));
  const schema = z.object({ n: z.string() });

  const fast = tool(
    async () => {
      log.push("fast");
      return "fast is done";
    },
    { name: "fast", schema },
  );
  const slow = tool(
    async (_, { signal }) => {
      log.push("slow starts");
      try {
        await sleep(30_000, undefined, { signal });
      } catch (error) {
        log.push("slow cleans up");
        throw error;
      }
      return "never";
    },
    { name: "slow", schema },
  );
  const ignoresIt = async () => {
    log.push("deaf starts");
    await sleep(100);
    log.push("deaf ends");
    return "deaf is done";
  };
  const deaf = new DynamicStructuredTool({ name: "deaf", description: "d", schema, func: ignoresIt });
  const asks = tool(async () => interrupt("?") as string, { name: "asks", schema });
  const tools = [fast, slow, deaf, asks];

  const results = (messages: BaseMessage[]) =>
    Object.fromEntries(messages.filter((m) => m.type === "tool").map((m) => [m.name, m.text]));
  const call = (...names: string[]) => ai("look", ...names.map((name) => tc(name, { n: "1" })));

  test("in parallel", async () => {
    const { graph } = agent([call("slow", "fast")], tools);
    await stopOnce(graph, () => log.includes("slow starts"));
    const messages = await messagesOf(graph);
    expect(results(messages)).toEqual({ slow: DEFAULT_NOTICES.unfinished, fast: "fast is done" });
    expect(log).toContain("slow cleans up");
    expect(problem(messages)).toBeUndefined();
    const stopped = messages[2] as ToolMessage;
    expect(markOf(stopped)).toBe("unfinished");
    expect(stopped.id).toMatch(/^stoppable_/);
    expect(stopped.status).toBe("error");
  });

  test.each([
    [5000, "deaf is done"],
    [10, DEFAULT_NOTICES.unfinished],
  ])("one that ignores the signal, %i ms", async (timeout, expected) => {
    const { graph } = agent([call("deaf")], tools, { stopTimeout: timeout });
    await stopOnce(graph, () => log.includes("deaf starts"));
    expect(results(await messagesOf(graph))).toEqual({ deaf: expected });
  });

  test("LangChain gives up at once on one made with `tool`", async () => {
    // The timeout can't help there. If this fails, LangChain waits now, and the docs should say so.
    const impatient = tool(ignoresIt, { name: "deaf", schema });
    const { graph } = agent([call("deaf")], [impatient]);
    await stopOnce(graph, () => log.includes("deaf starts"));
    expect(results(await messagesOf(graph))).toEqual({ deaf: DEFAULT_NOTICES.unfinished });
    expect(log).not.toContain("deaf ends");
  });

  test("the caller's own signal still aborts everything", async () => {
    const { graph } = agent([call("slow")], tools);
    const abort = new AbortController();
    const run = graph.invoke(say(), { ...CONFIG, control: new Stop(), signal: abort.signal });
    const failed = expect(run).rejects.toThrow();
    await until(() => log.includes("slow starts"));
    abort.abort();
    await failed;
    await until(() => log.includes("slow cleans up"));
  });

  test("an interrupt waits for the tools beside it", async () => {
    // LangGraph shows an interrupt once the other tools are done. A stop until then takes it back.
    const { graph } = agent([call("asks", "slow")], tools);
    await stopOnce(graph, () => log.includes("slow starts"));
    expect((await graph.getState(CONFIG)).tasks).toEqual([]);
    const messages = await messagesOf(graph);
    expect(results(messages)).toEqual({ asks: DEFAULT_NOTICES.waiting, slow: DEFAULT_NOTICES.unfinished });
  });

  test("an interrupt waits for a tool that starts a bit later", async () => {
    const late = createMiddleware({
      name: "Late",
      wrapToolCall: async (request, handler) => {
        if (request.toolCall.name === "slow") for (let i = 0; i < 3; i++) await sleep(1);
        return handler(request);
      },
    });
    const { graph } = agentOn(new MemorySaver(), call("asks", "slow"), [late]);
    await stopOnce(graph, () => log.includes("slow starts"));
    expect((await graph.getState(CONFIG)).tasks).toEqual([]);
    const messages = await messagesOf(graph);
    expect(results(messages)).toEqual({ asks: DEFAULT_NOTICES.waiting, slow: DEFAULT_NOTICES.unfinished });
  });

  test("an interrupt doesn't wait for a tool that never starts", async () => {
    const answers = createMiddleware({
      name: "Answers",
      wrapToolCall: async (request, handler) =>
        request.toolCall.name === "slow"
          ? new ToolMessage({ content: "not today", tool_call_id: request.toolCall.id ?? "" })
          : handler(request),
    });
    const { graph } = agentOn(new MemorySaver(), call("asks", "slow"), [answers]);
    await graph.invoke(say(), { ...CONFIG, control: new Stop() });
    expect(await openInterrupts(graph as never, CONFIG)).toHaveLength(1);
    expect(log).not.toContain("slow starts");
  });

  test("real results survive several crashes", async () => {
    // Every new message that breaks off puts more checkpoints on top of the one with the results.
    const checkpointer = new MemorySaver();
    const repaired: unknown[] = [];
    const breaksOff = createMiddleware({
      name: "BreaksOff",
      beforeAgent: async ({ messages }) => {
        const fixed = await repair(messages, { checkpointer });
        if (!fixed) return undefined;
        repaired.push(results(fixed));
        throw new Error("before the repair is saved");
      },
    });
    const { graph } = agentOn(checkpointer, call("asks", "fast"), [breaksOff]);
    await graph.invoke(say(), CONFIG);
    for (let i = 0; i < 5; i++) await expect(graph.invoke(say("again"), CONFIG)).rejects.toThrow("before the repair");
    expect(repaired).toEqual(Array(5).fill({ asks: DEFAULT_NOTICES.unfinished, fast: "fast is done" }));
  });

  function agentOn(
    checkpointer: MemorySaver,
    turn: ReturnType<typeof ai>,
    before: ReturnType<typeof stoppableMiddleware>[],
  ) {
    const model = new Scripted({ turns: [turn, ai("fine")] });
    const middleware = [...before, stoppableMiddleware({ checkpointer })];
    return { model, graph: createAgent({ model, tools, middleware, checkpointer } as never) as unknown as Runs };
  }

  test("a message instead of resuming keeps the real results", async () => {
    const checkpointer = new MemorySaver();
    const { model, graph } = agentOn(checkpointer, call("asks", "fast"), []);
    await graph.invoke(say(), { ...CONFIG, control: new Stop() });
    await graph.invoke(say("never mind"), { ...CONFIG, control: new Stop() });
    expect(texts(model.seen[1]!)).toEqual(["hi", "look", DEFAULT_NOTICES.unfinished, "fast is done", "never mind"]);
    expect(problem(model.seen[1]!)).toBeUndefined();
  });

  test("a subagent in a tool stops with its tool", async () => {
    const inner = new Scripted({ turns: [ai(SLOW)], delay: 20 });
    const helper = tool(
      async () => {
        log.push("helper starts");
        await createAgent({ model: inner, tools: [] })
          .invoke(say())
          .catch((error) => {
            log.push("helper stops");
            throw error;
          });
        return "never";
      },
      { name: "helper", schema },
    );
    const { graph } = agent([call("helper")], [helper]);
    await stopOnce(graph, () => log.includes("helper starts"));
    await until(() => log.includes("helper stops"));
    expect(results(await messagesOf(graph))).toEqual({ helper: DEFAULT_NOTICES.unfinished });
  });

  describe("an agent in a tool that is stoppable itself, and has the same stop", () => {
    /** Runs the inner agent like people do: with the config of the tool, and maybe a thread of its own. */
    const nested = (inner: Runs, configurable?: object) => {
      const helper = tool(
        async (_, config) => {
          await inner.invoke(say(), configurable ? { ...config, configurable } : config);
          return "helped";
        },
        { name: "helper", schema },
      );
      return agent([call("helper"), ai("fine")], [helper]).graph;
    };

    test("asks", async () => {
      const model = new Scripted({ turns: [call("asks"), ai("inner is done")] });
      const inner = createAgent({ model, tools, middleware: [stoppableMiddleware()] });
      const graph = nested(inner as unknown as Runs);
      await graph.invoke(say(), { ...CONFIG, control: new Stop() });
      const [pending] = await openInterrupts(graph, CONFIG);
      expect(pending?.value).toBe("?");
      const command = await resume(graph, { [pending!.id]: "yes" }, CONFIG);
      await graph.invoke(command, { ...CONFIG, control: new Stop() });
      expect(texts(await messagesOf(graph))).toEqual(["hi", "look", "helped", "fine"]);
    });

    test.each([undefined, { thread_id: "own" }])("is stopped, configurable: %o", async (configurable) => {
      const model = new Scripted({ turns: [ai(SLOW)], delay: 5 });
      const notes: unknown[] = [];
      const llm = async (state: typeof MessagesAnnotation.State) => {
        log.push("inner starts");
        const messages = await reply((messages, config) => model.invoke(messages, config), state.messages);
        notes.push(...messages.map(markOf));
        return { messages };
      };
      const inner = new StateGraph(MessagesAnnotation).addNode("llm", llm).addEdge(START, "llm").compile();
      const graph = nested(inner as unknown as Runs, configurable);
      await stopOnce(graph, () => log.includes("inner starts"));
      await until(() => notes.length > 0);
      expect(notes).toContain("note");
      const messages = await messagesOf(graph);
      expect(messages.map(markOf)).toEqual([undefined, undefined, "unfinished", "note"]);
    });
  });

  test("currentStop() works in a tool", async () => {
    const seen: unknown[] = [];
    const look = tool(async () => String(seen.push(currentStop(), stopped())), { name: "look", schema });
    const { graph } = agent([call("look"), ai("fine")], [look]);
    const control = new Stop();
    await graph.invoke(say(), { ...CONFIG, control });
    expect(seen).toEqual([control, false]);
  });

  test("own graph", async () => {
    const checkpointer = new MemorySaver();
    const model = new Scripted({ turns: [call("slow", "fast"), ai("fine")] });
    const graph = new StateGraph(MessagesAnnotation)
      .addNode("llm", async (state) => ({
        messages: await reply((messages, config) => model.invoke(messages, config), state.messages, { checkpointer }),
      }))
      .addNode("tools", new ToolNode(stoppableTools(tools)))
      .addNode("own", async () => {
        log.push(`own node, stopped: ${stopped()}`);
        return {};
      })
      .addEdge(START, "llm")
      .addConditionalEdges("llm", toolsCondition, { tools: "tools", [END]: "own" })
      .addEdge("tools", "llm")
      .compile({ checkpointer }) as unknown as Runs;
    await stopOnce(graph, () => log.includes("slow starts"));
    expect(log.at(-1)).toBe("own node, stopped: true");
    const messages = await messagesOf(graph);
    expect(results(messages)).toEqual({ slow: DEFAULT_NOTICES.unfinished, fast: "fast is done" });
    expect(markOf(messages.at(-1)!)).toBe("note");
    expect(model.seen).toHaveLength(1);
    await graph.invoke(say("go on"), { ...CONFIG, control: new Stop() });
    expect((await messagesOf(graph)).at(-1)?.text).toBe("fine");
    expect(log.at(-1)).toBe("own node, stopped: false");
  });

  test("a handoff that ends after the stop", async () => {
    // LangGraph's own signals look like errors, but a tool that hands over to another agent did finish.
    const went: string[] = [];
    const handoff = async (signal: AbortSignal | undefined) => {
      log.push("starts");
      await sleep(30_000, undefined, signal && { signal }).catch(() => {});
      throw new ParentCommand(new Command({ goto: "other" }));
    };
    const node = async () => {
      await toolCall({ id: "1", name: "handoff" }, handoff).catch((error) => {
        if (error instanceof ParentCommand) went.push("other");
      });
      return {};
    };
    const graph = new StateGraph(MessagesAnnotation).addNode("n", node).addEdge(START, "n");
    await stopOnce(graph.compile({ checkpointer: new MemorySaver() }) as unknown as Runs, () => log.includes("starts"));
    expect(went).toEqual(["other"]);
  });
});

test("a call that the model had just asked for did not run", async () => {
  const marks: unknown[] = [];
  const asked = { name: "x", args: {}, id: "new", type: "tool_call" as const };
  const node = async () => {
    await modelCall(
      async () => new AIMessage({ content: "", tool_calls: [asked] }),
      (m) => [m],
    );
    currentStop()?.stop();
    // This run didn't ask for the old one, so an earlier run may have started it.
    for (const call of [asked, { ...asked, id: "old" }]) {
      marks.push(markOf((await toolCall(call, async () => "never")) as ToolMessage));
    }
    return {};
  };
  await new StateGraph(MessagesAnnotation)
    .addNode("n", node)
    .addEdge(START, "n")
    .compile()
    .invoke({ messages: [] }, { control: new Stop() });
  expect(marks).toEqual(["not_run", "unfinished"]);
});

test("one note per run", async () => {
  const model = new Scripted({ turns: [ai(SLOW)], delay: 2 });
  const llm = async (state: typeof MessagesAnnotation.State) => ({
    messages: await reply((messages, config) => model.invoke(messages, config), state.messages),
  });
  const graph = new StateGraph(MessagesAnnotation)
    .addNode("a", llm)
    .addNode("b", llm)
    .addEdge(START, "a")
    .addEdge("a", "b")
    .compile({ checkpointer: new MemorySaver() }) as unknown as Runs;
  await stopWhen(graph, (m) => m.text.includes("two"));
  expect((await messagesOf(graph)).map(markOf)).toEqual([undefined, undefined, "note"]);
});

test("a model finds the listener without being given the config", async () => {
  const model = new Scripted({ turns: [ai(SLOW)], delay: 2 });
  const node = async (state: typeof MessagesAnnotation.State, _: LangGraphRunnableConfig) => {
    const cut = await modelCall(
      () => model.invoke(state.messages),
      (m) => [m],
    );
    return { messages: ["message" in cut && cut.message ? cut.message : new AIMessage("nothing")] };
  };
  const graph = new StateGraph(MessagesAnnotation)
    .addNode("n", node)
    .addEdge(START, "n")
    .compile({ checkpointer: new MemorySaver() }) as unknown as Runs;
  await stopWhen(graph, (m) => m.text.includes("two"));
  expect((await messagesOf(graph))[1]?.text).toMatch(/^one two/);
});

test("without a stop, the model still gets the caller's signal", async () => {
  const { signal } = new AbortController();
  let got: AbortSignal | undefined;
  const node = async () => {
    await modelCall(
      async (config) => {
        got = config.signal;
        return new AIMessage("x");
      },
      (m) => [m],
    );
    return {};
  };
  await new StateGraph(MessagesAnnotation)
    .addNode("n", node)
    .addEdge(START, "n")
    .compile()
    .invoke({ messages: [] }, { signal });
  expect(got).toBeDefined();
});

test("repair needs no graph", async () => {
  const asks = new AIMessage({
    content: "",
    tool_calls: [{ name: "a", args: {}, id: "1", type: "tool_call" }],
    invalid_tool_calls: [{ name: "b", args: '{"x', id: "2", type: "invalid_tool_call" }],
  });
  const fixed = await repair([new HumanMessage("x"), asks, new HumanMessage("y")]);
  expect(fixed?.map(markOf)).toEqual([undefined, undefined, "unfinished", "cut_off", undefined]);
  expect(await repair(fixed!)).toBeNull();
  const late = await repair([asks, new ToolMessage({ content: "two", tool_call_id: "2" })]);
  expect(late?.slice(1).map((m) => (m as ToolMessage).tool_call_id)).toEqual(["1", "2"]);
});

test("repair removes an empty reply that a dead worker left", async () => {
  const messages = [new HumanMessage("x"), nothing(), new HumanMessage("y")];
  expect((await repair(messages))?.map((m) => m.text)).toEqual(["x", "y"]);
});

test("deepagents has one repair", async () => {
  const model = new Scripted({ turns: [ai("fine")] });
  const graph = createDeepAgent({ model, middleware: deepagentsMiddleware(), checkpointer: new MemorySaver() });
  const nodes = Object.keys((graph as unknown as { graph: { nodes: object } }).graph.nodes);
  expect(nodes.filter((name) => /patchToolCalls/i.test(name))).toEqual(["patchToolCallsMiddleware.before_agent"]);
  const call = new AIMessage({ content: "", tool_calls: [{ name: "a", args: {}, id: "1", type: "tool_call" }] });
  const out = await graph.invoke({ messages: [new HumanMessage("x"), call, new HumanMessage("y")] }, CONFIG);
  expect(out.messages[2]?.text).toBe(DEFAULT_NOTICES.unfinished);
});

test("a subagent of deepagents stops with its run", async () => {
  const writer = new Scripted({ turns: [ai(`${SLOW} `.repeat(200))], delay: 5 }); // 8 seconds
  const call = tc("task", { description: "write", subagent_type: "writer" });
  const model = new Scripted({ turns: [ai("look", call), ai("fine")] });
  const checkpointer = new MemorySaver();
  const graph = createDeepAgent({
    model,
    middleware: deepagentsMiddleware({ checkpointer }),
    subagents: [{ name: "writer", description: "Writes", systemPrompt: "Write.", model: writer }],
    checkpointer,
  }) as unknown as Runs;
  const began = performance.now();
  await stopOnce(graph, () => writer.seen.length > 0);
  expect(performance.now() - began).toBeLessThan(2000);
  const messages = await messagesOf(graph);
  expect(messages.filter((m) => m.type === "tool").map((m) => m.text)).toEqual([DEFAULT_NOTICES.unfinished]);
  expect(markOf(messages.at(-1)!)).toBe("note");
  await graph.invoke(say("go on"), { ...CONFIG, control: new Stop() });
  expect((await messagesOf(graph)).at(-1)?.text).toBe("fine");
});
