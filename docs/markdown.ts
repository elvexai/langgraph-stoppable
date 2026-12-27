import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { LoadContext, Plugin } from "@docusaurus/types";
import { region } from "./region";
import sidebars from "./sidebars";
import type names from "./src/api.json";
import type { Language } from "./src/language";

/**
 * Every page as Markdown, for agents: `/limitations.md` for Python and `/limitations.typescript.md` for TypeScript.
 * The reference has one language per page, so only one file. `/llms.txt` lists them all.
 *
 * Why not a plugin from npm: docusaurus-plugin-llms strips our own tags, so the examples would be missing, and
 * @signalwire/docusaurus-plugin-llms-txt reads the built HTML, which has the text for Python only.
 */
const LABELS: Record<Language, string> = { python: "Python", typescript: "TypeScript" };
const FENCES: Record<Language, string> = { python: "python", typescript: "ts" };

type Item = string | { id?: string; items?: Item[] };
const ids = (items: Item[]): string[] => items.flatMap((i) => (typeof i === "string" ? [i] : i.items ? ids(i.items) : [i.id ?? ""]));

interface Page {
  id: string;
  /** Which languages it has. */
  languages: Language[];
}

const GUIDES: Page[] = ids(sidebars.guides as Item[]).map((id) => ({ id, languages: ["python", "typescript"] }));
const REFERENCE: Page[] = ids(sidebars.reference as Item[]).map((id) => ({
  id,
  languages: [id.startsWith("reference/python") ? "python" : "typescript"],
}));
const PAGES = [...GUIDES, ...REFERENCE];

/** Where the Markdown is, from the root of the site. */
function pathOf({ id, languages }: Page, language: Language): string {
  const name = id === "index" ? id : id.replace(/\/index$/, "");
  return `${name}${languages.length > 1 && language === "typescript" ? ".typescript" : ""}.md`;
}

export const fixStop = (text: string) => text.replaceAll("[`Stop`](#stop)", "[`Stop`](#stop-1)");

const read = (path: string, name: string) => region(path, readFileSync(join(__dirname, "examples", path), "utf8"), name);

const attribute = (tag: string, name: string): string | undefined => tag.match(new RegExp(`\\b${name}="([^"]*)"`))?.[1];

function example(tag: string, language: Language): string {
  const other = attribute(tag, "typescript");
  const shown = language === "typescript" && other ? language : "python";
  const path = shown === "typescript" ? `typescript/${other}` : attribute(tag, "python");
  return `\`\`\`${FENCES[shown]}\n${read(path ?? "", attribute(tag, "name") ?? "")}\n\`\`\``;
}

function render(page: Page, language: Language, root: string): string {
  // Not imported, because `npm start` would then keep the names that it began with
  const api: typeof names = JSON.parse(readFileSync(join(__dirname, "src/api.json"), "utf8"));
  const file = ["mdx", "md"].map((end) => join(__dirname, "content", `${page.id}.${end}`)).find(existsSync);
  if (!file) throw new Error(`There's no page ${page.id}`);

  const link = (all: string, target: string, anchor = "") => {
    if (/^[a-z]+:/.test(target)) return all;
    const id = target.startsWith("/") ? target.slice(1) : join(dirname(page.id), target).replace(/\.mdx?$/, "");
    const to = target ? PAGES.find((p) => p.id === id || p.id === `${id}/index`) : page;
    if (!to) throw new Error(`${page.id} links to ${target}, which isn't a page`);
    return `](${root}${pathOf(to, language)}${anchor})`;
  };

  const [drop, keep] = language === "python" ? ["Ts", "Py"] : ["Py", "Ts"];
  const text = fixStop(readFileSync(file, "utf8"))
    .replace(/^---\ntitle: (.*)\n(?:.*\n)*?---\n/, "# $1\n")
    .replace(/<Tabs [^>]*>([\s\S]*?)<\/Tabs>/g, (_, tabs: string) => {
      const tab = tabs.match(new RegExp(`<TabItem value="${language}"[^>]*>([\\s\\S]*?)</TabItem>`))?.[1];
      if (!tab) throw new Error(`${page.id} has tabs without ${language}`);
      return tab;
    })
    .replace(new RegExp(`<${drop}>[\\s\\S]*?</${drop}>`, "g"), "")
    .replace(new RegExp(`</?${keep}>`, "g"), "")
    .replace(/^:::(\w+)(?:\[(.*)\])?\n+([\s\S]*?)\n+:::$/gm, (_, kind: string, title: string | undefined, body: string) =>
      `**${title ?? kind[0]?.toUpperCase() + kind.slice(1)}:**${body.startsWith("- ") ? "\n\n" : " "}${body}`.replace(/^/gm, "> ").replace(/^> $/gm, ">"),
    )
    .replace(/^(```\w+)(.*) \{[\d,-]+\}$/gm, "$1$2") // which lines to highlight
    .replace("<StopPath />", "") // a drawing. The text next to it says the same
    .replace(/<Api name="(\w+)" \/>/g, (_, name: keyof typeof names) => `[\`${api[name][language].label}\`](${api[name][language].url})`)
    .replace(/\]\(([^)\s#]*)(#[^)\s]*)?\)/g, link)
    .replace(/\n{3,}/g, "\n\n")
    .replace(/<Example [^>]*\/>/g, (tag) => example(tag, language))
    .trim();
  const left = text.replace(/```[\s\S]*?```/g, "").match(/<\/?(?:Tabs|TabItem|Py|Ts|Api|Example|StopPath)\b.*/);
  if (left) throw new Error(`${page.id} still has ${left[0]}`);

  const other = page.languages.find((l) => l !== language);
  const about = other ? `> This page is for ${LABELS[language]}. [The same for ${LABELS[other]}](${root}${pathOf(page, other)}). ` : "> ";
  return `${text.replace(/^(# .*\n)/, `$1\n${about}[All pages](${root}llms.txt)\n`)}\n`;
}

function files(root: string, tagline: string): Map<string, string> {
  const all = new Map<string, string>();
  const list = (["python", "typescript"] as const).map((language) => {
    const lines = PAGES.filter((p) => p.languages.includes(language)).map((page) => {
      const text = render(page, language, root);
      all.set(pathOf(page, language), text);
      const title = text.match(/^# (.*)/)?.[1];
      return `- [${page.languages.length > 1 ? title : `Reference: ${title}`}](${root}${pathOf(page, language)})`;
    });
    return `## ${LABELS[language]}\n\n${lines.join("\n")}\n`;
  });
  return all.set("llms.txt", `# langgraph-stoppable\n\n> ${tagline}\n\n${list.join("\n")}`);
}

export default function markdown({ siteConfig }: LoadContext): Plugin {
  const { baseUrl, url, tagline } = siteConfig;
  return {
    name: "markdown",
    getPathsToWatch: () => [join(__dirname, "examples/**/*")],
    async postBuild({ outDir }) {
      for (const [path, text] of files(`${url}${baseUrl}`, tagline)) {
        mkdirSync(dirname(join(outDir, path)), { recursive: true });
        writeFileSync(join(outDir, path), text);
      }
    },
    configureWebpack: () => ({
      // `npm start` has no build, so make them when somebody asks
      devServer: {
        setupMiddlewares: (middlewares: unknown[]) => {
          // Docusaurus adds what this returns at the end, after its answer for pages it doesn't know. So go in front here
          middlewares.unshift({
            name: "markdown",
            middleware: (
              request: { path: string; headers: { host?: string } },
              response: { type(type: string): { send(text: string): void } },
              next: () => void,
            ) => {
              if (!/\.(md|txt)$/.test(request.path)) return next();
              const text = files(`http://${request.headers.host}${baseUrl}`, tagline).get(request.path.slice(baseUrl.length));
              return text ? response.type(request.path.endsWith("md") ? "text/markdown" : "text/plain").send(text) : next();
            },
          });
          return [];
        },
      },
    }) as ReturnType<NonNullable<Plugin["configureWebpack"]>>, // the types don't know `devServer`
  };
}
