import OriginalTabs from "@theme/Tabs";
import type { Props } from "@theme/Tabs";
import { Children, cloneElement, isValidElement, type ReactElement } from "react";

type Item = ReactElement<{ value: string; attributes?: { className?: string } }>;

/** Docusaurus tabs, with a class for each value. custom.css gives the languages their logos. */
export default function Tabs({ children, ...props }: Props) {
  const items = Children.toArray(children as Item[])
    .filter((item): item is Item => isValidElement(item))
    .map((item) => cloneElement(item, { attributes: { className: `lang-${item.props.value}` } }));
  return <OriginalTabs {...props}>{items as Props["children"]}</OriginalTabs>;
}
