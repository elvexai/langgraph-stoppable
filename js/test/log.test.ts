/** Every line that we log, with its level and fields. The messages are the same as in Python. */

import { setTimeout as sleep } from "node:timers/promises";
import { DynamicStructuredTool, tool } from "@langchain/core/tools";
import { interrupt, MemorySaver } from "@langchain/langgraph";
import { createAgent } from "langchain";
import {
  carryOn,
  type LogFields,
  type Logger,
  NotWaiting,
  openInterrupts,
  resume,
  Stop,
  setLogger,
  stop,
  ThreadBusy,
} from "langgraph-stoppable";
import { stoppableMiddleware } from "langgraph-stoppable/middleware";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { z } from "zod";
import { here, idAfter, Runs as SavedRuns, times } from "../src/shared.js";
import { ai, Scripted, tc } from "./fakes.js";
import { agent, CONFIG, type Runs, SLOW, say, stopWhen, until } from "./helpers.js";

const SECRET = "4111-1111";
const PREFIX = "[langgraph-stoppable] ";
type Line = [level: keyof Logger, message: string, fields: LogFields];
const all: Line[] = [];
const normal = { ...times };

/** The lines so far. Fails if one has something that people wrote, except in the error of a tool. */
function lines(...levels: (keyof Logger)[]): Line[] {
  return all
    .filter(([level]) => !levels.length || levels.includes(level))
    .map(([level, message, { threadId, ...fields }]) => {
      expect(message.startsWith(PREFIX)).toBe(true);
      expect(threadId).toBe("1");
      if (!message.includes("The error of tool")) expect(JSON.stringify([message, fields])).not.toContain(SECRET);
      return [level, message.slice(PREFIX.length), fields];
    });
}

beforeEach(() => {
  all.splice(0);
  const add = (level: keyof Logger) => (message: string, fields: LogFields) => void all.push([level, message, fields]);
  setLogger({ debug: add("debug"), info: add("info"), warn: add("warn") });
});
afterEach(() => {
  setLogger(undefined);
  Object.assign(times, normal);
  vi.restoreAllMocks();
});

const schema = z.object({});

test("a run step by step", async () => {
  const fast = tool(async () => SECRET, { name: "fast", schema });
  const { graph } = agent([ai("", tc("fast", { n: SECRET })), ai("done")], [fast]);
  await graph.invoke(say(SECRET), { ...CONFIG, control: new Stop({ runId: "r" }) });
  const got = lines();
  expect(lines("info", "warn")).toEqual([]);
  expect(got.every(([, , { runId }]) => runId === "r")).toBe(true);
  expect(got.filter(([, m]) => !m.includes("Listener")).map(([, m, { outcome }]) => [m, outcome])).toEqual([
    ["Model call started", undefined],
    ["Model call ended", "done"],
    ["Tool fast started", undefined],
    ["Tool fast ended", "done"],
    ["Model call started", undefined],
    ["Model call ended", "done"],
  ]);
  const count = (message: string) => got.filter(([, m]) => m === message).length;
  expect(count("Listener started")).toBeGreaterThan(0);
  expect(count("Listener ended")).toBe(count("Listener started"));
});

test.each(["stop_object", "same_process", "checkpointer"])("a stop says how it arrived: %s", async (source) => {
  if (source === "checkpointer") vi.spyOn(here, "get").mockReturnValue(undefined); // as on another server
  const { graph } = agent([ai(SLOW.repeat(100))]);
  const control = new Stop({ runId: "r", checkEvery: 20 });
  let asked = false;
  for await (const _ of await graph.stream(say(), { ...CONFIG, control, streamMode: "messages" })) {
    if (asked) continue;
    asked = true;
    if (source === "stop_object") control.stop();
    else await stop(graph, CONFIG, { runId: "r" });
  }
  expect(lines("info", "warn")).toEqual([
    ...(source === "stop_object"
      ? []
      : [["info", "Stop requested, run state: working", { runId: "r", runState: "working" }]]),
    ["info", `Stop received, source: ${source}`, { runId: "r", source }],
    ["info", "Model call cut off by a stop", { runId: "r", keptText: true }],
  ]);
});

test("a stop before the run and after it", async () => {
  const { graph } = agent([ai("fine")]);
  await stop(graph, CONFIG);
  await stop(graph, CONFIG, { runId: "r" });
  await graph.invoke(say(), { ...CONFIG, control: new Stop({ runId: "r" }) });
  await stop(graph, CONFIG, { runId: "r" });
  expect(lines("info", "warn")).toEqual([
    ["info", "Stop requested, run state: not_found", { runState: "not_found" }],
    ["info", "Stop requested, run state: not_found", { runId: "r", runState: "not_found" }],
    ["info", "Stop received, source: before_start", { runId: "r", source: "before_start" }],
    ["info", "Stop requested, run state: not_working", { runId: "r", runState: "not_working" }],
  ]);
});

test.each(["left", "fails", "waits", "waits_tool"])("a stopped tool: %s", async (name) => {
  let began = false;
  const make = (its: string, func: (signal: AbortSignal | undefined) => Promise<string>) =>
    new DynamicStructuredTool({
      name: its,
      description: "d",
      schema,
      func: async (_input, _manager, config) => {
        began = true;
        return func(config?.signal);
      },
    });
  const tools = [
    make("left", () => sleep(300, "late")),
    make("fails", async (signal) => {
      await sleep(9000, "", { signal }).catch(() => {});
      throw new RangeError(SECRET);
    }),
    make("waits", (signal) => sleep(9000, "", { signal })),
    tool(
      async (_, { signal }) => {
        began = true;
        return sleep(9000, "", { signal });
      },
      { name: "waits_tool", schema },
    ),
  ];
  const { graph } = agent([ai("", tc(name))], tools, { stopTimeout: 50 });
  const control = new Stop();
  const run = graph.invoke(say(), { ...CONFIG, control });
  await until(() => began);
  control.stop();
  await run;
  const [, line] = lines("info", "warn");
  const [level, message, { tool: its, toolCallId, ...fields }] = line as Line;
  expect(its).toBe(name);
  expect(toolCallId).toBeTruthy();
  const cutOff = ["info", `Tool ${name} cut off by a stop`, {}];
  const late = `Tool ${name} didn't end in time after a stop, and was left behind. It may still be working`;
  const failed = "Tool fails failed while it was being stopped";
  expect([level, message, fields]).toEqual(
    {
      left: ["warn", late, { stopTimeout: 50 }],
      fails: ["warn", failed, { errorType: "RangeError" }],
      waits: cutOff,
      waits_tool: cutOff,
    }[name],
  );
  const errors = lines("debug").filter(([, m]) => m === "The error of tool fails");
  expect(errors.map(([, , { err }]) => (err as Error).message)).toEqual(name === "fails" ? [SECRET] : []);
});

test("a tool that fails by itself", async () => {
  const fails = tool(
    async () => {
      throw new RangeError(SECRET);
    },
    { name: "fails", schema },
  );
  const { graph } = agent([ai("", tc("fails")), ai("fine")], [fails]);
  await graph.invoke(say(), { ...CONFIG, control: new Stop() }).catch(() => {});
  const ended = lines("debug").filter(([, m]) => m === "Tool fails ended");
  expect(ended.map(([, , { outcome }]) => outcome)).toEqual(["failed"]);
  expect(lines("info", "warn")).toEqual([]);
});

test("a repair, and decisions", async () => {
  const asks = tool(async () => interrupt(SECRET) as string, { name: "asks", schema });
  const { graph } = agent([ai("", tc("asks")), ai("fine")], [asks]);
  await graph.invoke(say(), { ...CONFIG, control: new Stop() });
  expect(lines().find(([, m]) => m === "Tool asks ended")?.[2].outcome).toBe("interrupted");
  await expect(resume(graph, { old: SECRET }, CONFIG)).rejects.toThrow(NotWaiting);
  const refused = "Decision refused, because the interrupt isn't open";
  expect(lines().at(-1)).toEqual(["debug", refused, { interruptIds: ["old"] }]);
  const [pending] = await openInterrupts(graph, CONFIG);
  await resume(graph, { [pending!.id]: SECRET }, CONFIG); // and then the server dies
  await carryOn(graph, CONFIG);
  const continuing = ["info", "Continuing after a crash", { lostDecisions: 1, wasStopped: false }];
  expect(lines().at(-1)).toEqual(continuing);
  await graph.invoke(say(), { ...CONFIG, control: new Stop() });
  expect(lines("info", "warn")).toEqual([
    continuing,
    ["info", "Conversation repaired", { keptResults: 0, standIns: 1 }],
  ]);
});

test("other runs of the thread", async () => {
  const { graph } = agent([ai(SLOW.repeat(100)), ai("fine")]);
  times.beat = 50;
  const control = new Stop({ runId: "first" });
  const first = graph.invoke(say(), { ...CONFIG, control });
  await until(() => all.some(([, m]) => m.includes("Listener started")));
  await expect(graph.invoke(say(), { ...CONFIG, control: new Stop({ runId: "second" }) })).rejects.toThrow(ThreadBusy);
  const refused = "Run refused, because another one works in this thread";
  expect(lines()).toContainEqual(["debug", refused, { runId: "second" }]);
  control.stop();
  await first;
});

test("a run whose server died", async () => {
  Object.assign(times, { beat: 100, dead: 100 });
  const { graph, checkpointer } = agent([ai("fine")]);
  await new SavedRuns(checkpointer, "1").write(idAfter(undefined), 1, true, { runId: "dead" });
  await graph.invoke(say(), { ...CONFIG, control: new Stop({ runId: "next" }) });
  const died = "The last run of this thread seems to have died. Starting without it";
  expect(lines("info", "warn")).toEqual([["info", died, { runId: "next", lastRunId: "dead" }]]);
});

/** Can't save our rows, or only slowly. */
function broken(put: () => Promise<void>) {
  const checkpointer = new MemorySaver();
  const normally = checkpointer.put.bind(checkpointer);
  checkpointer.put = async (config, ...rest) => {
    if (config.configurable?.checkpoint_ns === "__stoppable__") await put();
    return normally(config, ...rest);
  };
  const model = new Scripted({ turns: [ai("fine")] });
  const middleware = [stoppableMiddleware({ checkpointer })];
  return createAgent({ model, tools: [], middleware, checkpointer }) as unknown as Runs;
}

const gone = async () => {
  throw new Error("gone");
};

test("warnings about the checkpointer say which run", async () => {
  await broken(gone).invoke(say(), { ...CONFIG, control: new Stop({ runId: "r" }) });
  const got = lines("warn");
  expect(got.length).toBeGreaterThan(0);
  for (const [, message, { runId, err }] of got) {
    expect(message).toMatch(/^Couldn't save/);
    expect([runId, (err as Error).message]).toEqual(["r", "gone"]);
  }

  all.splice(0);
  times.patience = 20;
  let saves = 0;
  const slow = broken(async () => void (++saves > 1 && (await sleep(100))));
  await slow.invoke(say(), { ...CONFIG, control: new Stop() });
  const text = "The checkpointer is slow. Others may think for a moment that this run still works";
  expect(lines("warn")).toEqual([["warn", text, {}]]);
});

test("without a logger, only warnings go to the console", async () => {
  const calls = (["debug", "info", "log", "warn"] as const).map((level) =>
    vi.spyOn(console, level).mockImplementation(() => {}),
  );
  setLogger(undefined);
  await stopWhen(agent([ai(SLOW)]).graph, (m) => m.text.includes("two"));
  for (const call of calls) expect(call).not.toHaveBeenCalled();
  await broken(gone).invoke(say(), { ...CONFIG, control: new Stop() });
  expect(calls[3]).toHaveBeenCalled();
});

test("with a logger, nothing goes to the console", async () => {
  const warned = vi.spyOn(console, "warn").mockImplementation(() => {});
  await broken(gone).invoke(say(), { ...CONFIG, control: new Stop() });
  expect(warned).not.toHaveBeenCalled();
  expect(lines("warn").length).toBeGreaterThan(0);
});

test("a logger that fails doesn't end the run", async () => {
  const fails = () => {
    throw new Error("the logger is broken");
  };
  setLogger({ debug: fails, info: fails, warn: fails });
  const { graph } = agent([ai("fine")]);
  await graph.invoke(say(), { ...CONFIG, control: new Stop() });
  await stop(graph, CONFIG);
});
