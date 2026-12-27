import Head from "@docusaurus/Head";
import { useDoc } from "@docusaurus/plugin-content-docs/client";
import useBaseUrl from "@docusaurus/useBaseUrl";
import Footer from "@theme-original/DocItem/Footer";
import { useLanguage } from "../../language";

/** With a link to the page as Markdown. See markdown.ts. */
export default function FooterWithMarkdown() {
  const { permalink, source } = useDoc().metadata;
  const home = useBaseUrl("/");
  const typescript = useLanguage() === "typescript" && source.endsWith(".mdx");
  const url = `${permalink === home ? `${home}index` : permalink}${typescript ? ".typescript" : ""}.md`;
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
