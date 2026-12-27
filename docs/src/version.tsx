import { useActivePluginAndVersion } from "@docusaurus/plugin-content-docs/client";

/** Where the version of this page begins, without a slash at the end. */
export const useVersionPath = () => (useActivePluginAndVersion({ failfast: true })?.activeVersion?.path ?? "").replace(/\/$/, "");
