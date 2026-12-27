import Head from "@docusaurus/Head";
import { useDoc } from "@docusaurus/plugin-content-docs/client";
import Footer from "@theme-original/DocItem/Footer";
import { useLanguage } from "../../language";
import { useVersionPath } from "../../version";

/** With a link to the page as Markdown. See markdown.ts. */
export default function FooterWithMarkdown() {
  const { permalink, source } = useDoc().metadata;
  const home = useVersionPath();
  const typescript = useLanguage() === "typescript" && source.endsWith(".mdx");
  const url = `${permalink.replace(/\/$/, "") === home ? `${home}/index` : permalink}${typescript ? ".typescript" : ""}.md`;
  return (
    <>
      <Head>
        <link rel="alternate" type="text/markdown" href={url} />
      </Head>
      <Footer />
      <p className="margin-top--lg">
        <a href={url}>This page as Markdown</a>
      </p>
    </>
  );
}
