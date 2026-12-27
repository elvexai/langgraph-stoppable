/** One server, as a process of its own. `node server.mjs <built package> <database> <thread> <what>` */

import { setTimeout as sleep } from "node:timers/promises";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, AIMessageChunk, HumanMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { END, MessagesAnnotation, START, StateGraph } from "@langchain/langgraph";
import { PostgresSaver } from "@langchain/langgraph-checkpoint-postgres";

const [, , built, database, thread, what] = process.argv;
const { carryOn, reply, Stop, stop, ThreadBusy, toolCall } = await import(built);
Object.assign((await import(built.replace("index.js", "shared.js"))).times, { beat: 300, dead: 1500 }); // so that nobody waits long
const say = (...words) => process.stdout.write(`${words.join(" ")}\n`);
const checkpointer = PostgresSaver.fromConnString(database);
const call = { id: "call_1", name: "slow", args: {} };

class Talks extends BaseChatModel {
  _llmType() {
    return "talks";
  }
  async *_streamResponseChunks(_messages, { signal }, manager) {
    for (let i = 0; i < 2000; i += 1) {
      await sleep(5, undefined, { signal });
      const chunk = new ChatGenerationChunk({ text: "word ", message: new AIMessageChunk("word ") });
      await manager?.handleLLMNewToken("word ", undefined, undefined, undefined, undefined, { chunk });
      yield chunk;
    }
  }
}
const model = new Talks({});
const llm = async ({ messages }) => {
  const asked = messages.at(-1)?.text === "tool";
  const speak = async (all, config) =>
    asked ? new AIMessage({ content: "", tool_calls: [call] }) : model.invoke(all, config);
  return { messages: await reply(speak, messages, { checkpointer }) };
};
const tools = async () => ({
  messages: [
    await toolCall(call, async (signal) => {
      say("tool");
      await new Promise((_, reject) => {
        const timer = setTimeout(() => {}, 60_000);
        signal?.addEventListener("abort", () => {
          clearTimeout(timer);
          reject(signal.reason);
        });
      });
    }),
  ],
});
const graph = new StateGraph(MessagesAnnotation)
  .addNode("llm", llm)
  .addNode("tools", tools)
  .addEdge(START, "llm")
  .addConditionalEdges("llm", ({ messages }) => (messages.at(-1).tool_calls?.length ? "tools" : END), ["tools", END])
  .addEdge("tools", "llm")
  .compile({ checkpointer });
const config = { configurable: { thread_id: thread } };

if (what === "stop") say("stopped", await stop(graph, config));
else if (what === "messages") {
  const { messages } = (await graph.getState(config)).values;
  say("messages", JSON.stringify(messages.map((m) => m.additional_kwargs.stoppable ?? m.type)));
} else {
  const input = what === "carry" ? await carryOn(graph, config) : { messages: [new HumanMessage(what)] };
  let begun = false;
  try {
    for await (const _ of await graph.stream(input, { ...config, control: new Stop(), streamMode: "messages" })) {
      if (!begun) say("text");
      begun = true;
    }
    say("ended");
  } catch (e) {
    if (!(e instanceof ThreadBusy)) throw e;
    say("busy");
  }
}
await checkpointer.end();
