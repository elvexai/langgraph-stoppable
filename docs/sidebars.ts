import type { SidebarsConfig } from "@docusaurus/plugin-content-docs";

const sidebars: SidebarsConfig = {
  guides: [
    "index",
    "getting-started",
    "how-it-works",
    {
      type: "category",
      label: "Guides",
      collapsible: false,
      items: ["guides/stopping", "guides/queueing", "guides/background-tasks", "guides/persistence", "guides/human-in-the-loop", "guides/agents", "guides/subagents", "guides/custom-graphs", "guides/production", "guides/repair", "guides/logging"],
    },
    "limitations",
  ],
  reference: [
    { type: "doc", id: "reference/python", className: "lang-python" },
    {
      type: "category",
      label: "TypeScript",
      className: "lang-typescript",
      collapsible: false,
      items: ["reference/typescript/index", "reference/typescript/middleware"],
    },
  ],
};

export default sidebars;
