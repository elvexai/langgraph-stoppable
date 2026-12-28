/** What the integration tests note about tokens. Free, with the fake model. */

import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, test } from "vitest";
import { ai } from "./fakes.js";
import { agent, SLOW, stopWhen } from "./helpers.js";
import { Usage } from "./usage.js";

test("counts replies, also those that were cut off", async () => {
  const file = join(mkdtempSync(join(tmpdir(), "usage-")), "usage.jsonl");
  const { model, graph } = agent([ai("fine"), ai(SLOW)]);
  model.callbacks = [new Usage("a", "b", file)];
  await stopWhen(graph, () => false);
  await stopWhen(graph, (m) => m.text.includes("two"));
  const entries = readFileSync(file, "utf8").trim().split("\n");
  expect(entries.map((line) => JSON.parse(line))).toEqual([
    { provider: "a", model: "b", started: 1 },
    { provider: "a", model: "b", ended: 1, input: 1, cached: 0, output: 1 },
    { provider: "a", model: "b", started: 1 },
  ]);
});
