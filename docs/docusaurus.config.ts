import type * as Preset from "@docusaurus/preset-classic";
import type { Config } from "@docusaurus/types";
import { themes } from "prism-react-renderer";
import markdown, { fixStop } from "./markdown";
import { released } from "./released";

/** Types from other packages in the TypeScript reference. */
const langchain = (path: string, ...names: string[]) =>
  Object.fromEntries(names.map((name) => [name, `https://reference.langchain.com/javascript/${path}/${name}`]));

const repo = process.env.DOCS_REPO; // only when published

const config: Config = {
  title: "langgraph-stoppable",
  tagline: "Stop a LangGraph run at any moment, and send the next message.",
  favicon: "favicon.svg",
  trailingSlash: false,
  // GitHub Pages passes these in. See .github/workflows/docs.yml
  url: process.env.DOCS_URL ?? "http://localhost:3000",
  baseUrl: process.env.DOCS_BASE_URL ?? "/",
  onBrokenLinks: "throw",
  onBrokenAnchors: "throw",
  markdown: {
    // TypeDoc links the class `Stop` to the function `stop`, because their anchors only differ in the number
    preprocessor: ({ fileContent }) => fixStop(fileContent),
    format: "detect", mermaid: true, hooks: { onBrokenMarkdownLinks: "throw" } },
  future: { v4: true, faster: true },
  plugins: [
    markdown,
    // Mermaid needs what d3-transition adds to d3-selection. d3 says that it has no side effects, so the bundler would
    // leave that out, and moving the mouse over a diagram would throw.
    () => ({ name: "d3-for-mermaid", configureWebpack: () => ({ module: { rules: [{ test: /node_modules[\\/]d3[\\/]/, sideEffects: true }] } }) }),
    [
      "docusaurus-plugin-typedoc",
      {
        entryPoints: ["../js/src/index.ts", "../js/src/middleware.ts"],
        tsconfig: "../js/tsconfig.build.json",
        out: "content/reference/typescript",
        readme: "none",
        router: "module",
        entryFileName: "modules",
        sidebar: { autoConfiguration: false },
        disableSources: true,
        excludeExternals: true,
        excludePrivate: true,
        excludeInternal: true,
        hideBreadcrumbs: true,
        hidePageHeader: true,
        useCodeBlocks: false,
        groupOrder: ["Functions", "Classes", "*"], // functions first, so that their anchors win over properties of the same name
        pageTitleTemplates: {
          module: ({ name }: { name: string }) => (name === "index" ? "langgraph-stoppable" : `langgraph-stoppable/${name}`),
        },
        parametersFormat: "table",
        interfacePropertiesFormat: "table",
        externalSymbolLinkMappings: {
          "@langchain/langgraph": langchain("langchain-langgraph/index", "Command", "RunControl"),
          "@langchain/langgraph-checkpoint": langchain("langchain-langgraph-checkpoint/index", "BaseCheckpointSaver"),
          "@langchain/core": langchain("langchain-core/messages", "AIMessage", "BaseMessage", "HumanMessage", "ToolMessage"),
          langchain: { AgentMiddleware: "https://reference.langchain.com/javascript/langchain/index/createMiddleware" },
        },
      },
    ],
  ],
  presets: [
    [
      "classic",
      {
        docs: {
          path: "content", routeBasePath: "/", sidebarPath: "./sidebars.ts",
          // The newest release is at "/", and main at "/next". Before the first release, main is at "/"
          versions: { current: { label: "Next (unreleased)", path: released.length ? "next" : undefined } },
          editUrl:
            repo &&
            (({ versionDocsDirPath, docPath }) =>
              docPath.startsWith("reference/") ? undefined : `${repo}/edit/main/docs/${versionDocsDirPath}/${docPath}`),
        },
        blog: false,
        theme: { customCss: "./src/css/custom.css" },
      } satisfies Preset.Options,
    ],
  ],
  themes: ["@docusaurus/theme-mermaid", ["@easyops-cn/docusaurus-search-local", { docsRouteBasePath: "/", docsDir: "content", indexBlog: false, hashed: true }]],
  themeConfig: {
    colorMode: { respectPrefersColorScheme: true },
    announcementBar: released.length
      ? undefined
      : { id: "unreleased", content: "Nothing is released yet. These docs describe the code on the main branch.", isCloseable: false },
    navbar: {
      title: "langgraph-stoppable",
      items: [
        { type: "docSidebar", sidebarId: "guides", label: "Guides", position: "left" },
        { type: "docSidebar", sidebarId: "reference", label: "Reference", position: "left" },
        { type: "docsVersionDropdown", position: "right" },
        ...(repo ? [{ href: repo, label: "GitHub", position: "right" as const }] : []),
      ],
    },
    mermaid: { theme: { light: "neutral", dark: "dark" } },
    prism: { theme: themes.github, darkTheme: themes.dracula, additionalLanguages: ["bash", "python"] },
  } satisfies Preset.ThemeConfig,
};

export default config;
