import { useStorageSlot } from "@docusaurus/theme-common";
import type { ReactNode } from "react";

export type Language = "python" | "typescript";

/** The language of the code tabs. Docusaurus keeps the choice of `<Tabs groupId="lang">` under this key. */
export function useLanguage(): Language {
  const [value] = useStorageSlot("docusaurus.tab.lang");
  return value === "typescript" ? "typescript" : "python";
}

/** Text for one language only. */
export const Py = ({ children }: { children: ReactNode }) => (useLanguage() === "python" ? <>{children}</> : null);
export const Ts = ({ children }: { children: ReactNode }) => (useLanguage() === "typescript" ? <>{children}</> : null);
