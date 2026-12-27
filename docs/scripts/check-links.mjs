// Checks our links to LangChain's reference against its sitemap. A missing page there still answers with "200 OK".
import { existsSync, readdirSync, readFileSync } from "node:fs";

const pages = (dir) => readdirSync(dir, { recursive: true }).filter((f) => /\.mdx?$/.test(f)).map((f) => `${dir}/${f}`);
const files = ["src/api.json", ...["content", "versioned_docs"].filter((dir) => existsSync(dir)).flatMap(pages)];
const used = new Set(files.flatMap((f) => readFileSync(f, "utf8").match(/https:\/\/reference\.langchain\.com\/[^\s")#]+/g) ?? []));
const sitemap = await (await fetch("https://reference.langchain.com/sitemap.xml")).text();
const known = new Set([...sitemap.matchAll(/<loc>([^<]+)/g)].map((m) => m[1]));
const missing = [...used].filter((url) => !known.has(url));
console.log(`${used.size} links, ${missing.length} missing`, ...missing);
process.exitCode = missing.length || !used.size ? 1 : 0;
