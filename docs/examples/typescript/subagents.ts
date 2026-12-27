import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import type { StructuredToolInterface } from "@langchain/core/tools";
import type { BaseCheckpointSaver } from "@langchain/langgraph";
import { createDeepAgent } from "deepagents";
import { createAgent, tool } from "langchain";
import { deepagentsMiddleware, stoppableMiddleware } from "langgraph-stoppable/middleware";
import { z } from "zod";

export function buildDeepAgent(model: BaseChatModel, smallModel: BaseChatModel, checkpointer: BaseCheckpointSaver) {
  // #region deepagents
  const agent = createDeepAgent({
    model,
    middleware: deepagentsMiddleware({ checkpointer }), // only here, not in the subagent
    subagents: [
      {
        name: "researcher",
        description: "Researches a question.",
        systemPrompt: "You are a thorough researcher.",
        model: smallModel,
      },
    ],
    checkpointer,
  });
  // #endregion deepagents
  return agent;
}

export function buildAgent(model: BaseChatModel, smallModel: BaseChatModel, checkpointer: BaseCheckpointSaver) {
  // #region tool
  const researcher = createAgent({ model: smallModel });

  const research = tool(
    async ({ question }) => {
      const result = await researcher.invoke({ messages: [{ role: "user", content: question }] }); // no new Stop() here
      return result.messages.at(-1)?.text ?? "";
    },
    { name: "research", description: "Research a question.", schema: z.object({ question: z.string() }) },
  );

  const agent = createAgent({
    model,
    tools: [research],
    middleware: [stoppableMiddleware({ checkpointer })],
    checkpointer,
  });
  // #endregion tool
  return agent;
}

export function researcherWithMemory(smallModel: BaseChatModel, tools: StructuredToolInterface[]) {
  // #region memory
  const researcher = createAgent({
    model: smallModel,
    tools,
    middleware: [stoppableMiddleware()], // repairs the subagent's own conversation
    checkpointer: true, // LangGraph then keeps it, in the checkpointer of the main agent
  });
  // #endregion memory
  return researcher;
}
