import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import { type BaseCheckpointSaver, END, MessagesAnnotation, Send, START, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { reply, stoppableTools, stopped } from "langgraph-stoppable";

type State = typeof MessagesAnnotation.State;

export function build(
  model: BaseChatModel & Required<Pick<BaseChatModel, "bindTools">>,
  tools: StructuredToolInterface[],
  checkpointer: BaseCheckpointSaver,
) {
  // #region graph
  const withTools = model.bindTools(tools);
  const system = { role: "system", content: "You are a helpful assistant." };

  const llm = async (state: State) => ({
    // without this package: [await withTools.invoke([system, ...state.messages])]
    messages: await reply(
      (messages, config) => withTools.invoke([system, ...messages], config), // this config, not the one of the node
      state.messages,
      { checkpointer },
    ),
  });

  const route = (state: State) => {
    const last = state.messages.at(-1);
    const calls = AIMessage.isInstance(last) ? (last.tool_calls ?? []) : [];
    return calls.length ? calls.map((call) => new Send("tools", { ...state, lg_tool_call: call })) : END;
  };

  const agent = new StateGraph(MessagesAnnotation)
    .addNode("llm", llm)
    .addNode("tools", new ToolNode(stoppableTools(tools)))
    .addEdge(START, "llm")
    .addConditionalEdges("llm", route, ["tools", END])
    .addEdge("tools", "llm")
    .compile({ checkpointer });
  // #endregion graph
  return agent;
}

export const sent: string[] = [];

async function sendEmail(text: string) {
  sent.push(text);
}

// #region node
export async function emailReply(state: State) {
  const last = state.messages.at(-1);
  if (last && !stopped()) await sendEmail(last.text); // your own code. After a stop, this would be half a message
  return {};
}
// #endregion node
