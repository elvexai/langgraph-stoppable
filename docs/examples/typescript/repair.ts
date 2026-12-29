import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { RemoveMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import {
  type BaseCheckpointSaver,
  END,
  MessagesAnnotation,
  REMOVE_ALL_MESSAGES,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { createAgent } from "langchain";
import { repair } from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";

type State = typeof MessagesAnnotation.State;

export function build(model: BaseChatModel, tools: StructuredToolInterface[], checkpointer: BaseCheckpointSaver) {
  // #region agent
  const agent = createAgent({
    model,
    tools,
    middleware: [stoppableMiddleware({ checkpointer })],
    checkpointer,
  });
  // #endregion agent
  return agent;
}

export function buildGraph(model: BaseChatModel, checkpointer: BaseCheckpointSaver) {
  const llm = async (state: State) => ({ messages: [await model.invoke(state.messages)] });

  // #region node
  const repairThread = async (state: State) => {
    const repaired = await repair(state.messages, { checkpointer });
    if (!repaired) return {}; // nothing was missing
    return { messages: [new RemoveMessage({ id: REMOVE_ALL_MESSAGES }), ...repaired] };
  };

  const graph = new StateGraph(MessagesAnnotation)
    .addNode("repairThread", repairThread)
    .addNode("llm", llm) // your own node that calls the model
    .addEdge(START, "repairThread")
    .addEdge("repairThread", "llm")
    .addEdge("llm", END)
    .compile({ checkpointer });
  // #endregion node
  return graph;
}
