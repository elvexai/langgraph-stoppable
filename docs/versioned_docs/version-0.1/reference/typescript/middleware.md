# langgraph-stoppable/middleware

## Functions

### deepagentsMiddleware()

> **deepagentsMiddleware**(`options?`): [`AgentMiddleware`](https://reference.langchain.com/javascript/langchain/index/createMiddleware)\<`any`, `any`, `any`, readonly (`ClientTool` \| `ServerTool`)[], readonly (() => `StreamTransformer`\<`any`\>)[]\>[]

What to add at the end of `createDeepAgent`'s middleware.

```ts
createDeepAgent({ model, checkpointer, middleware: [..., ...deepagentsMiddleware({ checkpointer })] });
```

deepagents has a repair of its own that runs first, and tells the model that a tool didn't complete even if it did.
This replaces it.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | [`StoppableOptions`](#stoppableoptions) | The checkpointer, other texts for the model, and how long to wait for a model or tool after a stop. |

#### Returns

[`AgentMiddleware`](https://reference.langchain.com/javascript/langchain/index/createMiddleware)\<`any`, `any`, `any`, readonly (`ClientTool` \| `ServerTool`)[], readonly (() => `StreamTransformer`\<`any`\>)[]\>[]

***

### stoppableMiddleware()

> **stoppableMiddleware**(`options?`): [`AgentMiddleware`](https://reference.langchain.com/javascript/langchain/index/createMiddleware)

Lets a `Stop` end the agent at any moment. **Put it last in the list of middleware.**

```ts
createAgent({ model, tools, checkpointer, middleware: [..., stoppableMiddleware({ checkpointer })] });
```

A stop cuts off everything that comes after it, together with the model or tool: a middleware there that removes
personal data never sees the cut-off text, and one that logs tools never gets to its end.

Pass the agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their results
when the user writes something else.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | [`StoppableOptions`](#stoppableoptions) | The checkpointer, other texts for the model, and how long to wait for a model or tool after a stop. |

#### Returns

[`AgentMiddleware`](https://reference.langchain.com/javascript/langchain/index/createMiddleware)

## Interfaces

### StoppableOptions

What you can set for the middleware.

#### Extends

- [`ToolCallOptions`](index.md#toolcalloptions)
- `Pick`\<[`RepairOptions`](index.md#repairoptions), `"checkpointer"`\>

#### Properties

| Property | Type | Description | Inherited from |
| ------ | ------ | ------ | ------ |
| <a id="property-checkpointer"></a> `checkpointer?` | [`BaseCheckpointSaver`](https://reference.langchain.com/javascript/langchain-langgraph-checkpoint/index/BaseCheckpointSaver)\<`number`\> | The graph's own checkpointer. With it, tools that had finished keep their real result. | [`ReplyOptions`](index.md#replyoptions).[`checkpointer`](index.md#property-checkpointer-2) |
| <a id="property-neverrerun"></a> `neverRerun?` | readonly `string`[] | Names of tools that `carryOn` must not run again if they may have worked before a crash. The model reads that they may or may not have taken effect. Use it with `durability: "sync"`, else a crash can lose the call itself, and the model asks for it again. | [`ToolCallOptions`](index.md#toolcalloptions).[`neverRerun`](index.md#property-neverrerun) |
| <a id="property-notices"></a> `notices?` | `Partial`\<[`StopNotices`](index.md#stopnotices)\> | Other texts for what the model is told after a stop. | [`ToolCallOptions`](index.md#toolcalloptions).[`notices`](index.md#property-notices-2) |
| <a id="property-stoptimeout"></a> `stopTimeout?` | `number` | How many milliseconds to wait, after a stop, for the model call or tool that was cut off to end. Then the run ends without it. 5000 if left out. Before a stop, there is no limit: they can take as long as they need. | [`ToolCallOptions`](index.md#toolcalloptions).[`stopTimeout`](index.md#property-stoptimeout-2) |
