// Freezes the pages in content/ as a version of the docs: `npm run new-version 0.1`. Does it again if it exists already.
//
// Docusaurus only copies the pages. They also show code from examples/, and link to names in src/api.json, and both change
// with main. So this writes the code and the links into the copy.
import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, relative } from "node:path";
import { region } from "../region.ts";

const version = process.argv[2] ?? "";
if (!/^\d+\.\d+$/.test(version)) throw new Error("Give the version without the patch, such as: npm run new-version 0.1");

const run = (...args) => execFileSync("npx", args, { stdio: "inherit" });
const dir = `versioned_docs/version-${version}`;
if (existsSync("versions.json")) {
  const others = JSON.parse(readFileSync("versions.json", "utf8")).filter((name) => name !== version);
  writeFileSync("versions.json", `${JSON.stringify(others, null, 2)}\n`);
  if (!others.length) rmSync("versions.json");
}
rmSync(dir, { recursive: true, force: true });
rmSync(`versioned_sidebars/version-${version}-sidebars.json`, { force: true });
run("docusaurus", "build"); // also writes the TypeScript reference
run("docusaurus", "docs:version", version);

const api = JSON.parse(readFileSync("src/api.json", "utf8"));
const code = (path, name, fence) => `\`\`\`${fence}\n${region(path, readFileSync(`examples/${path}`, "utf8"), name)}\n\`\`\``;
const tab = (value, label, text) => `<TabItem value="${value}" label="${label}">\n\n${text}\n\n</TabItem>`;

for (const page of readdirSync(dir, { recursive: true }).filter((file) => /\.mdx?$/.test(file))) {
  /** From `/reference/python#stop` to the file, so that the link stays in this version. */
  const own = (url) =>
    url.replace(/^\/([^#]+)/, (_, id) => {
      const file = [`${id}.md`, `${id}.mdx`, `${id}/index.md`].find((name) => existsSync(`${dir}/${name}`));
      if (!file) throw new Error(`${page} links to ${url}, which isn't a page`);
      const path = relative(dirname(page), file);
      return path.startsWith(".") ? path : `./${path}`;
    });
  const link = (name, language) => `[\`${api[name][language].label}\`](${own(api[name][language].url)})`;
  const names = /<Api name="(\w+)" \/>/g;
  const text = readFileSync(`${dir}/${page}`, "utf8")
    .replace(/<Py>[\s\S]*?<\/Py>/g, (part) => part.replace(names, (_, name) => link(name, "python")))
    .replace(/<Ts>[\s\S]*?<\/Ts>/g, (part) => part.replace(names, (_, name) => link(name, "typescript")))
    .replace(names, (_, name) => `<Py>${link(name, "python")}</Py><Ts>${link(name, "typescript")}</Ts>`)
    .replace(/<Example ([^>]*)\/>/g, (_, given) => {
      const { python, typescript, name } = Object.fromEntries([...given.matchAll(/(\w+)="([^"]*)"/g)].map((m) => [m[1], m[2]]));
      const first = code(python, name, "python");
      if (!typescript) return first;
      return `<Tabs groupId="lang">\n${tab("python", "Python", first)}\n${tab("typescript", "TypeScript", code(`typescript/${typescript}`, name, "ts"))}\n</Tabs>`;
    });
  if (/<(Api|Example)\b/.test(text)) throw new Error(`${page} still has an <Api> or <Example>`);
  writeFileSync(`${dir}/${page}`, text);
}
