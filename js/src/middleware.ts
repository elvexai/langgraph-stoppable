/** Stopping for `createAgent` and deepagents. Needs `langchain`. */

import { AIMessage, type BaseMessage, RemoveMessage } from "@langchain/core/messages";
import { mergeConfigs, type Runnable, RunnableBinding, RunnableSequence } from "@langchain/core/runnables";
import { getConfig, REMOVE_ALL_MESSAGES } from "@langchain/langgraph";
import { type AgentMiddleware, createMiddleware, type ModelRequest } from "langchain";
import { type Added, CutOff, listenedCall, onlyText, type ToolCallOptions, toolCall, withSignal } from "./calls.js";
import { callsOf, isNothing, nothing, type RepairOptions, repair } from "./messages.js";
import { currentStop, missingNote, stopped } from "./stop.js";

/** What you can set for the middleware. */
export interface StoppableOptions extends ToolCallOptions, Pick<RepairOptions, "checkpointer"> {}

/**
 * Lets a `Stop` end the agent at any moment. **Put it last in the list of middleware.**
 *
 * ```ts
 * createAgent({ model, tools, checkpointer, middleware: [..., stoppableMiddleware({ checkpointer })] });
 * ```
 *
 * A stop cuts off everything that comes after it, together with the model or tool: a middleware there that removes
 * personal data never sees the cut-off text, and one that logs tools never gets to its end.
 *
 * Pass the agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their results
 * when the user writes something else.
 *
 * @param options The checkpointer, other texts for the model, and how long to wait for a model or tool after a
 *   stop.
 */
export function stoppableMiddleware(options: StoppableOptions = {}): AgentMiddleware {
  const { notices } = options;
  return createMiddleware({
    name: "StoppableMiddleware",
    beforeAgent: beforeAgent(options),

    // LangChain can skip everybody's `afterAgent` after a jump, so the note goes along.
    beforeModel: {
      canJumpTo: ["end"],
      hook: async ({ messages }) => {
        const stop = currentStop();
        if (!stop?.stopped) return undefined;
        await stop._shared.record(getConfig());
        return { jumpTo: "end" as const, messages: missingNote(messages, notices) };
      },
    },

    wrapModelCall: async (request, handler) => {
      const response = await listenedCall(
        async (added) => handler({ ...request, model: withAdded(request.model, added) }),
        messagesOf,
        options,
      );
      return response instanceof CutOff ? (response.message ?? nothing()) : response;
    },

    /** Makes sure that nobody asks for approval after a stop. */
    afterModel: {
      canJumpTo: ["end"],
      hook: ({ messages }) => {
        const last = messages.at(-1);
        // Without the jump, the approval middleware would ask about an older reply.
        const drop = () => ({
          jumpTo: "end" as const,
          messages: [new RemoveMessage({ id: last?.id as string }), ...missingNote(messages, notices)],
        });
        if (isNothing(last)) return drop();
        if (!stopped()) return undefined;
        if (!AIMessage.isInstance(last)) return { jumpTo: "end" as const, messages: missingNote(messages, notices) };
        if (!callsOf(last).length) return undefined; // no jump, because that skips other middleware. One may clean the text
        const kept = onlyText(last);
        // Without text, nobody saw anything of this reply. The jump skips middleware that cleans arguments, so they
        // can't stay.
        return kept.length ? { messages: kept } : drop();
      },
    },

    wrapToolCall: (request, handler) =>
      toolCall(
        request.toolCall,
        async (signal) => {
          const { tool } = request;
          return handler(tool && "invoke" in tool ? { ...request, tool: withSignal(tool as never, signal) } : request);
        },
        options,
      ),

    afterAgent: ({ messages }) => {
      const added = missingNote(messages, notices);
      return added.length ? { messages: added } : undefined;
    },
  });
}

/**
 * What to add at the end of `createDeepAgent`'s middleware.
 *
 * ```ts
 * createDeepAgent({ model, checkpointer, middleware: [..., ...deepagentsMiddleware({ checkpointer })] });
 * ```
 *
 * deepagents has a repair of its own that runs first, and tells the model that a tool didn't complete even if it did.
 * This replaces it.
 *
 * @param options The checkpointer, other texts for the model, and how long to wait for a model or tool after a
 *   stop.
 */
export function deepagentsMiddleware(options: StoppableOptions = {}): AgentMiddleware[] {
  // deepagents swaps a built-in middleware for one with the same name
  const repairs = createMiddleware({ name: "patchToolCallsMiddleware", beforeAgent: beforeAgent(options) });
  return [repairs, stoppableMiddleware(options)];
}

const beforeAgent = (options: RepairOptions) => async (state: { messages: BaseMessage[] }) => {
  const repaired = await repair(state.messages, options);
  return repaired ? { messages: [new RemoveMessage({ id: REMOVE_ALL_MESSAGES }), ...repaired] } : undefined;
};

function messagesOf(response: unknown): BaseMessage[] {
  if (AIMessage.isInstance(response)) return [response];
  // with a structured response
  const { messages } = response as { messages?: unknown };
  return Array.isArray(messages) ? messages : [];
}

type Model = ModelRequest["model"];

/**
 * The same model, which also has these callbacks and this signal. LangChain asks for the tools to be bound first, and
 * then invokes what it gets with a config of its own. Not `modelSettings`: OpenAI's models read them too late.
 */
function withAdded(model: Model, added: Added): Model {
  const bind = (bound: Runnable) => new RunnableBinding({ bound, config: added, kwargs: {} });
  if (RunnableBinding.isRunnableBinding(model)) {
    const { bound, kwargs, configFactories, config } = model;
    return new RunnableBinding({
      bound,
      config: mergeConfigs(config, added),
      ...(kwargs && { kwargs }),
      ...(configFactories && { configFactories }),
    }) as Model;
  }
  if (RunnableSequence.isRunnableSequence(model)) {
    // LangChain takes it apart to bind the tools, and would lose what is around the whole.
    const steps = model.steps.map((step) => ("bindTools" in step ? withAdded(step as never, added) : step));
    return RunnableSequence.from(steps as never) as never;
  }
  // Everything else stays as it is, because LangChain and other middleware look at what model it is.
  return new Proxy(model, {
    get(target, key) {
      const value = Reflect.get(target, key);
      if (key === "constructor" || typeof value !== "function") return value;
      if (key !== "bindTools") return value.bind(target);
      return (...args: unknown[]) => bind(value.apply(target, args));
    },
  });
}
