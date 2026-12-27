/**
 * One region of a file in examples/, with the imports that it uses. So every example on the site says what comes from
 * this package, and nobody has to remember it. The page and its Markdown version both use this.
 */
export function region(path: string, source: string, name: string): string {
  const [, indented] = source.split(new RegExp(`^ *(?:#|//) #(?:end)?region ${name}$`, "m"));
  if (!indented) throw new Error(`${path} has no region "${name}"`);
  const indent = indented.match(/^\n+( *)/)?.[1] ?? ""; // a region can be inside a function, which the page doesn't show
  const code = indented.replace(new RegExp(`^${indent}`, "gm"), "");
  const [head = ""] = source.split(/^(?: *(?:#|\/\/) #region |export |def |async |class )/m); // only the imports and types
  const python = path.endsWith(".py");
  const words = code.replace(python ? /"""[\s\S]*?"""|#.*$/gm : /\/\*[\s\S]*?\*\/|\/\/.*$/gm, "");
  const uses = (item: string) => new RegExp(`\\b${item.trim().split(/\s+/).at(-1)}\\b`).test(words);
  const pick = (names: string) => names.split(",").filter((item) => item.trim() && uses(item)).map((item) => item.trim());
  const imports = python
    ? head
        .replace(/^from (\S+) import (?:\(([^)]*)\)|(.*))\n/gm, (_, from: string, many?: string, one?: string) => {
          const names = pick(many ?? one ?? "");
          return names.length ? `from ${from} import ${names.join(", ")}\n` : "";
        })
        .replace(/^import (\w+)\n/gm, (all, module: string) => (uses(module) ? all : ""))
    : head
        .replace(/^import (type )?\{([^}]*)\} from (".*");\n/gm, (_, type = "", many: string, from: string) => {
          const names = pick(many);
          return names.length ? `import ${type}{ ${names.join(", ")} } from ${from};\n` : "";
        })
        .replace(/^type (\w+) = .*;\n/gm, (all, type: string) => (uses(type) ? all : ""));
  return `${imports.replace(/\n{3,}/g, "\n\n").trim()}\n\n${code.trim()}`.trim();
}
