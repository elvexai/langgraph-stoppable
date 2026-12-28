import { BaseCallbackHandler } from "@langchain/core/callbacks/base";
import type { AIMessage, BaseMessage } from "@langchain/core/messages";
import type { ChatGeneration, LLMResult } from "@langchain/core/outputs";
import { countTokensApproximately, type ReactAgent } from "langchain";
import type { Stop } from "langgraph-stoppable";

// #region count
/** Guesses while a reply is written. Then the numbers of the provider replace the guess, if it gives any. */
class TokenCount extends BaseCallbackHandler {
  name = "token_count";
  override awaitHandlers = true;
  readonly calls = new Map<string, { input: number; output: number }>(); // for each model call

  override handleChatModelStart(_model: unknown, messages: BaseMessage[][], runId: string) {
    this.calls.set(runId, { input: countTokensApproximately(messages[0] ?? []), output: 0 });
  }

  override handleLLMNewToken(text: string, _index: unknown, runId: string) {
    const call = this.calls.get(runId);
    if (call) call.output += text.length / 4; // a token has about 4 characters in English
  }

  override handleLLMEnd(result: LLMResult, runId: string) {
    const reply = result.generations[0]?.[0] as ChatGeneration | undefined;
    const message = reply?.message as AIMessage | undefined;
    const usage = message?.usage_metadata;
    const call = this.calls.get(runId);
    if (usage) this.calls.set(runId, { input: usage.input_tokens, output: usage.output_tokens });
    else if (call && message) call.output = message.text.length / 4; // it may have come in one piece
  }
}

/** Gives the input and output tokens of this run, also if it was stopped. */
export async function send(agent: ReactAgent, threadId: string, text: string, control: Stop) {
  const count = new TokenCount();
  const options = {
    configurable: { thread_id: threadId },
    callbacks: [count],
    control,
    streamMode: "messages" as const,
  };
  for await (const _ of await agent.stream({ messages: [{ role: "user", content: text }] }, options)) {
    // show it on the page
  }
  const calls = [...count.calls.values()];
  const sum = (kind: "input" | "output") => Math.round(calls.reduce((all, call) => all + call[kind], 0));
  return { input: sum("input"), output: sum("output") };
}
// #endregion count
