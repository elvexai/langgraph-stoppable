import Link from "@docusaurus/Link";
import { useVersionPath } from "../version";
import names from "../api.json";
import { useLanguage } from "../language";

/** A name from the API, linked to the reference of the chosen language: ours, or LangChain's. */
export function Api({ name }: { name: keyof typeof names }) {
  const { label, url } = names[name][useLanguage()];
  const version = useVersionPath();
  return (
    <Link to={url.startsWith("/") ? version + url : url}>
      <code>{label}</code>
    </Link>
  );
}
