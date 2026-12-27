/** Agents and graphs to stop, and tools that write down what they really did. */

import { setTimeout as sleep } from "node:timers/promises";
import { AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import { DynamicStructuredTool, type StructuredToolInterface, tool } from "@langchain/core/tools";
import {
  type BaseCheckpointSaver,
  END,
  interrupt,
  MessagesAnnotation,
  Send,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { createDeepAgent } from "deepagents";
import { type AgentMiddleware, createAgent, createMiddleware, humanInTheLoopMiddleware } from "langchain";
import { reply, stoppableTools } from "langgraph-stoppable";
import { deepagentsMiddleware, stoppableMiddleware } from "langgraph-stoppable/middleware";
import { z } from "zod";
import { ai, Scripted, tc } from "./fakes.js";
import type { Runs } from "./helpers.js";
import type { Random } from "./random.js";

export const SHAPES = {
  agent: "createAgent",
  neighbors: "with a middleware that uses every hook",
  deep: "deepagents",
  asks: "tools that ask",
  twice: "tools that interrupt twice, and do something in between",
  approval: "LangChain's approval middleware",
  helpers: "subagents called by tools. They ask too",
  "own toolnode": "own graph, all calls in one task. Resuming it is refused",
  "own send": "own graph, one task per call",
  "own subgraph": "own graph as a node of another one",
} as const;
export type Shape = keyof typeof SHAPES;
export const ASKING: ReadonlySet<Shape> = new Set<Shape>([
  "asks",
  "twice",
  "approval",
  "helpers",
  "own toolnode",
  "own send",
  "own subgraph",
]);

type Kind = "quick" | "change" | "stubborn" | "shaky" | "pay";
type Event = "hold" | "start" | "done";
const schema = z.object({ n: z.string() });

export class World {
  readonly did = new Map<string, Event[]>();
  /** What a person said yes to. */
  readonly allowed = new Set<string>();
  readonly #plans = new Map<string, [Kind[], Kind[]]>();
  /** Whether subagents are stoppable themselves, and share the stop. */
  readonly #sharesStop: boolean;
  /** Tools that must never run twice. */
  readonly once: readonly Kind[];
  #replies = 0;

  constructor(
    readonly shape: Shape,
    readonly rnd: Random,
  ) {
    this.#sharesStop = shape === "helpers" && rnd.next() < 0.5;
    this.once = rnd.next() < 0.5 ? ["change", "pay"] : [];
  }

  /** The tools of each reply in this turn. Always several at once in the first. */
  plan(turn: string, calm: boolean): void {
    const kinds: Kind[] = ["quick", "change", "stubborn", "change"];
    // calm: nothing that asks or fails, so that the conversation can end
    if (!calm) kinds.push(...(ASKING.has(this.shape) ? (["pay", "pay"] as const) : (["shaky"] as const)));
    const some = (from: number, to: number) =>
      Array.from({ length: this.rnd.int(from, to) }, () => this.rnd.pick(kinds));
    this.#plans.set(turn, [some(3, 8), some(1, 2)]);
  }

  /** The next reply follows from the conversation, so any worker can go on where another one was. */
  readonly follow = (messages: BaseMessage[]) => {
    const start = messages.findLastIndex((m) => m.type === "human" && m.text.startsWith("Q"));
    const turn = messages[start]!.text.slice(1);
    const done = messages.slice(start).filter((m) => AIMessage.isInstance(m) && m.tool_calls?.length).length;
    const plan = this.#plans.get(turn)?.[done];
    if (!plan) return ai(`R${turn} is all there is`);
    const again = this.#replies++; // another number if the model is asked again, because it then wants a new call
    return ai(
      `R${turn} says ${done} and looks`,
      ...plan.map((kind, i) => tc(kind, { n: `${turn}/${done}${i}-${again}${kind}` })),
    );
  };

  #log(n: string, ...events: Event[]) {
    this.did.set(n, [...(this.did.get(n) ?? []), ...events]);
  }

  tools(): StructuredToolInterface[] {
    const { rnd } = this;
    const pause = (signal?: AbortSignal) => sleep(rnd.next() * 3, undefined, signal && { signal });
    const work = async (n: string, signal?: AbortSignal, fails = false) => {
      await pause(signal);
      this.#log(n, "start");
      await pause(signal);
      if (fails && rnd.next() < 0.3) throw new Error("a tool broke");
      this.#log(n, "done");
      return `did ${n}`;
    };
    const quick = tool(
      async ({ n }) => {
        this.#log(n, "start", "done");
        return `did ${n}`;
      },
      { name: "quick", schema },
    );
    const change = tool(({ n }, { signal }) => work(n, signal), { name: "change", schema });
    const shaky = tool(({ n }, { signal }) => work(n, signal, true), { name: "shaky", schema });
    // Not made with `tool`, which would give up on it at once.
    const stubborn = new DynamicStructuredTool({
      name: "stubborn",
      description: "Ignores the signal",
      schema,
      func: ({ n }: { n: string }) => work(n),
    });

    const asks = async ({ n }: { n: string }, { signal }: { signal?: AbortSignal }) => {
      await pause(signal);
      if (this.shape === "twice") {
        if (interrupt({ n, first: true }) !== "yes") return `refused ${n}`;
        this.#log(n, "hold");
      }
      if (this.shape !== "approval" && interrupt({ n }) !== "yes") return `refused ${n}`;
      return work(n, signal);
    };
    const helper = async ({ n }: { n: string }, config: object) => {
      const follow = (messages: BaseMessage[]) =>
        messages.at(-1)?.type === "tool" ? ai("INNER done") : ai("INNER asks", tc("inner_pay", { n }));
      const inner = createAgent({
        model: new Scripted({ follow }),
        tools: [tool(asks, { name: "inner_pay", schema })],
        middleware: this.#sharesStop ? [stoppableMiddleware()] : [],
      });
      const result = await inner.invoke({ messages: [new HumanMessage("go")] }, this.#sharesStop ? config : undefined);
      return result.messages.find((m) => m.type === "tool")?.text ?? "nothing";
    };
    const pay = tool(this.shape === "helpers" ? helper : asks, { name: "pay", schema });
    return [quick, change, shaky, stubborn, pay];
  }

  build(checkpointer: BaseCheckpointSaver, timeout: number): { model: Scripted; graph: Runs } {
    const model = new Scripted({ follow: this.follow });
    const tools = this.tools();
    const ours = stoppableMiddleware({ checkpointer, stopTimeout: timeout, neverRerun: this.once });
    const { shape } = this;
    const make = () => {
      if (shape === "own toolnode" || shape === "own send" || shape === "own subgraph") {
        return ownGraph(shape, model, tools, checkpointer, timeout, this.once);
      }
      if (shape === "deep") {
        return createDeepAgent({
          model,
          tools,
          middleware: deepagentsMiddleware({ checkpointer, stopTimeout: timeout, neverRerun: this.once }),
          checkpointer,
        });
      }
      const before: AgentMiddleware[] =
        shape === "neighbors"
          ? [neighbor()]
          : shape === "approval"
            ? [humanInTheLoopMiddleware({ interruptOn: { pay: true } }) as AgentMiddleware]
            : [];
      const middleware: AgentMiddleware[] = [...before, ours];
      return createAgent({ model, tools, middleware, checkpointer });
    };
    return { model, graph: make() as unknown as Runs };
  }
}

export function ownGraph(
  shape: "own toolnode" | "own send" | "own subgraph",
  model: Scripted,
  tools: StructuredToolInterface[],
  checkpointer: BaseCheckpointSaver,
  timeout: number,
  neverRerun: readonly string[] = [],
) {
  type State = typeof MessagesAnnotation.State;
  const llm = async (state: State) => ({
    messages: await reply((messages, config) => model.invoke(messages, config), state.messages, {
      checkpointer,
      stopTimeout: timeout,
    }),
  });
  const route = (state: State) => {
    const last = state.messages.at(-1);
    const calls = AIMessage.isInstance(last) ? (last.tool_calls ?? []) : [];
    if (!calls.length) return END;
    return shape === "own toolnode" ? "tools" : calls.map((c) => new Send("tools", { ...state, lg_tool_call: c }));
  };
  const graph = new StateGraph(MessagesAnnotation)
    .addNode("llm", llm)
    .addNode("tools", new ToolNode(stoppableTools(tools, { stopTimeout: timeout, neverRerun })))
    .addEdge(START, "llm")
    .addEdge("tools", "llm")
    .addConditionalEdges("llm", route, ["tools", END]);
  if (shape !== "own subgraph") return graph.compile({ checkpointer });
  return new StateGraph(MessagesAnnotation)
    .addNode("agent", graph.compile())
    .addNode("after", async () => ({}))
    .addEdge(START, "agent")
    .addEdge("agent", "after")
    .compile({ checkpointer });
}

const neighbor = () => {
  const pass = async () => {
    await null;
    return undefined;
  };
  return createMiddleware({
    name: "Neighbor",
    beforeAgent: pass,
    beforeModel: pass,
    afterModel: pass,
    afterAgent: pass,
    wrapModelCall: async (request, handler) => handler(request),
    wrapToolCall: async (request, handler) => handler(request),
  });
};
