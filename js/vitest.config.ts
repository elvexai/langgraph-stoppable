import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

const src = (file: string) => fileURLToPath(new URL(`./src/${file}`, import.meta.url));

export default defineConfig({
  resolve: {
    alias: {
      "langgraph-stoppable/middleware": src("middleware.ts"),
      "langgraph-stoppable": src("index.ts"),
    },
    preserveSymlinks: true, // test/examples is a link to the examples of the docs
  },
  test: {
    include: ["test/**/*.test.ts"],
    testTimeout: 10_000,
    globalSetup: "test/usage.ts",
    reporters: ["default", ["junit", { outputFile: "junit.xml" }]], // how long each test took, for scripts/slowest.py
  },
});
