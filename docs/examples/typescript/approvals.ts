import { createInterface } from "node:readline/promises";
import type { RunnableConfig } from "@langchain/core/runnables";
import { tool } from "@langchain/core/tools";
import { interrupt, type StateSnapshot } from "@langchain/langgraph";
import type { HITLRequest, ReactAgent } from "langchain";
import { carryOn, NotWaiting, openInterrupts, resume, Stop } from "langgraph-stoppable";
import { z } from "zod";

type Approval = { message: string };
type Answer = { type: "approve" | "reject" };

// #region tool
export const pay = tool(
  async ({ amount }) => {
    if (interrupt({ message: `Pay ${amount}?` }) !== "yes") return "The user said no.";
    return `Paid ${amount}.`;
  },
  { name: "pay", description: "Pay an invoice.", schema: z.object({ amount: z.number() }) },
);
// #endregion tool

// #region checked
export const transfer = tool(
  async ({ to, amount }) => {
    const { approved } = interrupt({ to, amount }); // your UI sends back what the user saw
    if (approved?.to !== to || approved?.amount !== amount) return "The user didn't approve this.";
    return `Sent ${amount} to ${to}.`;
  },
  { name: "transfer", description: "Send money.", schema: z.object({ to: z.string(), amount: z.number() }) },
);
// #endregion checked

// #region terminal
export async function askAndResume(agent: ReactAgent, config: RunnableConfig, runId: string) {
  const terminal = createInterface(process.stdin, process.stdout);
  const decisions: Record<string, string> = {};
  for (const pending of await openInterrupts<Approval>(agent, config)) {
    decisions[pending.id] = await terminal.question(`${pending.value.message} (yes or no) `);
  }
  terminal.close();
  if (!Object.keys(decisions).length) return; // no tool is waiting
  const command = await resume(agent, decisions, config);
  const options = { ...config, control: new Stop({ runId }), streamMode: "messages" as const };
  for await (const [token] of await agent.stream(command, options)) process.stdout.write(token.text);
}
// #endregion terminal

// #region middleware
/** The decision for each id, as `resume` takes them. */
export async function askAboutToolCalls(agent: ReactAgent, config: RunnableConfig) {
  const terminal = createInterface(process.stdin, process.stdout);
  const decisions: Record<string, { decisions: Answer[] }> = {};
  for (const pending of await openInterrupts<HITLRequest>(agent, config)) {
    const answers: Answer[] = [];
    for (const action of pending.value.actionRequests) {
      const answer = await terminal.question(`Run ${action.name} with ${JSON.stringify(action.args)}? (yes or no) `);
      answers.push({ type: answer === "yes" ? "approve" : "reject" });
    }
    decisions[pending.id] = { decisions: answers }; // one for each action, in the same order
  }
  terminal.close();
  return decisions;
}
// #endregion middleware

// #region web
/** First request: what should the page ask? Empty if no tool is waiting. */
export async function getApprovals(agent: ReactAgent, config: RunnableConfig) {
  const open = await openInterrupts<Approval>(agent, config);
  return open.map(({ id, value }) => ({ id, message: value.message }));
}

/** Second request: the user decided. `approvalId` is one of the ids from the first, and `runId` a new one. */
export function decide(agent: ReactAgent, config: RunnableConfig, approvalId: string, decision: string, runId: string) {
  return alone(config.configurable?.thread_id, async () => {
    try {
      const command = await resume(agent, { [approvalId]: decision }, config);
      const options = { ...config, control: new Stop({ runId }), streamMode: "messages" as const };
      for await (const _ of await agent.stream(command, options)); // show it on the page, in the same way as your other runs
      return true;
    } catch (error) {
      if (error instanceof NotWaiting) return false; // somebody has decided already, or the conversation went on
      throw error;
    }
  });
}

/** One at a time for each thread. With more than one server, this has to be a lock in Redis or your database. */
export const busy = new Map<string, Promise<unknown>>();

async function alone<T>(threadId: string, work: () => Promise<T>): Promise<T> {
  const before = busy.get(threadId);
  const mine = Promise.resolve(before?.catch(() => {})).then(work);
  busy.set(threadId, mine);
  try {
    return await mine;
  } finally {
    if (busy.get(threadId) === mine) busy.delete(threadId);
  }
}
// #endregion web

// #region carry_on
export async function afterACrash(agent: ReactAgent, config: RunnableConfig, runId: string) {
  const command = await carryOn(agent, config); // with decisions that got lost
  const state: StateSnapshot = await agent.getState(config);
  if (command || (state.tasks.length && !(await openInterrupts(agent, config)).length)) {
    const options = { ...config, control: new Stop({ runId }), streamMode: "messages" as const };
    for await (const _ of await agent.stream(command, options)); // show it on the page, in the same way as your other runs
  }
}
// #endregion carry_on
