/** Notes what each reply of a real model used, for `scripts/costs.py`. */

import { execFileSync } from "node:child_process";
import { appendFileSync, existsSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { BaseCallbackHandler } from "@langchain/core/callbacks/base";
import { AIMessage, AIMessageChunk } from "@langchain/core/messages";
import type { ChatGeneration, LLMResult } from "@langchain/core/outputs";

const FILE = fileURLToPath(new URL("../usage.jsonl", import.meta.url));

/** A reply that was cut off never ends. Several processes write at once, so each line goes in whole. */
export class Usage extends BaseCallbackHandler {
  name = "usage";
  override awaitHandlers = true;

  constructor(
    readonly provider: string,
    readonly model: string,
    readonly file = FILE,
  ) {
    super();
  }

  #note(numbers: Record<string, number>): void {
    const { provider, model } = this;
    appendFileSync(this.file, `${JSON.stringify({ provider, model, ...numbers })}\n`);
  }

  override handleChatModelStart(): void {
    this.#note({ started: 1 });
  }

  override handleLLMEnd(output: LLMResult): void {
    const message = (output.generations[0]?.[0] as ChatGeneration | undefined)?.message;
    if (!AIMessage.isInstance(message) && !AIMessageChunk.isInstance(message)) return;
    const used = message.usage_metadata;
    if (!used) return;
    const cached = used.input_token_details?.cache_read ?? 0;
    this.#note({ ended: 1, input: used.input_tokens, cached, output: used.output_tokens });
  }
}

/** Vitest calls this before all tests, and what it returns after them. */
export default function setup() {
  rmSync(FILE, { force: true });
  return () => {
    if (!existsSync(FILE)) return;
    const script = fileURLToPath(new URL("../../scripts/costs.py", import.meta.url));
    execFileSync("python3", [script, FILE], { stdio: "inherit" });
  };
}
