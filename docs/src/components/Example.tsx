import CodeBlock from "@theme/CodeBlock";
import TabItem from "@theme/TabItem";
import { region } from "../../region";
import Tabs from "./Tabs";

type Files = (path: string) => { default: string };
const files = (require as unknown as { context: (dir: string, deep: boolean, which: RegExp) => Files }).context("!!raw-loader!../../examples", true, /\.(py|ts)$/);

/** From a file in examples/, where the tests run it. */
const read = (path: string, name: string) => region(path, files(path).default, name);

/** Without `typescript`, there are no tabs. */
export function Example({ python, typescript, name }: { python: string; typescript?: string; name: string }) {
  if (!typescript) return <CodeBlock language="python">{read(`./${python}`, name)}</CodeBlock>;
  return (
    <Tabs groupId="lang">
      <TabItem value="python" label="Python">
        <CodeBlock language="python">{read(`./${python}`, name)}</CodeBlock>
      </TabItem>
      <TabItem value="typescript" label="TypeScript">
        <CodeBlock language="ts">{read(`./typescript/${typescript}`, name)}</CodeBlock>
      </TabItem>
    </Tabs>
  );
}
