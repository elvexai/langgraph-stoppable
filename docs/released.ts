import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import sidebars from "./sidebars";

/** The released versions, newest first. `npm run new-version` writes the file, so it's missing before the first release. */
const FILE = join(__dirname, "versions.json");
export const released: string[] = existsSync(FILE) ? JSON.parse(readFileSync(FILE, "utf8")) : [];

export interface Version {
  /** Where its pages are, from docs/. */
  dir: string;
  /** Where it is on the site: "" for the newest release, or for main while there is none. */
  path: string;
  sidebars: typeof sidebars;
}

export const versions: Version[] = [
  { dir: "content", path: released.length ? "next/" : "", sidebars },
  ...released.map((name, i) => ({
    dir: `versioned_docs/version-${name}`,
    path: i ? `${name}/` : "",
    sidebars: JSON.parse(readFileSync(join(__dirname, `versioned_sidebars/version-${name}-sidebars.json`), "utf8")) as typeof sidebars,
  })),
];
