# langgraph-stoppable

## Functions

### carryOn()

> **carryOn**(`graph`, `config`): `Promise`\<[`Command`](https://reference.langchain.com/javascript/langchain-langgraph/index/Command)\<`Record`\<`string`, [`JsonValue`](#jsonvalue)\>, `Record`\<`string`, `unknown`\>, `string`\> \| `null`\>

The input that makes a run go on whose worker died. Use it instead of `null`.

```ts
const input = await carryOn(graph, config);
for await (const part of await graph.stream(input, { ...config, control: new Stop() })) { ... }
```

With `null`, LangGraph can ask again what the user had decided just before the crash. And if the user had stopped that
run, it would go on anyway. With this, it only saves that it was stopped.

**Tools that were working when the worker died run again from their start**, as always in LangGraph. If one of them
can't safely run twice, name it in the `neverRerun` of `stoppableMiddleware`, or send a new message instead. The
model then reads that it may or may not have taken effect.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `graph` | [`Graph`](#graph) | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | `RunnableConfig` | The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`. |

#### Returns

`Promise`\<[`Command`](https://reference.langchain.com/javascript/langchain-langgraph/index/Command)\<`Record`\<`string`, [`JsonValue`](#jsonvalue)\>, `Record`\<`string`, `unknown`\>, `string`\> \| `null`\>

***

### currentStop()

> **currentStop**(`config?`): [`Stop`](#stop) \| `undefined`

The `Stop` of the run that this node or tool belongs to.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `config?` | `LangGraphRunnableConfig`\<`Record`\<`string`, `any`\>\> \| `undefined` | What LangGraph passes to a node or tool. It's only needed where there is no `AsyncLocalStorage`, and in a tool that doesn't run through this package. |

#### Returns

[`Stop`](#stop) \| `undefined`

***

### markOf()

> **markOf**(`message`): [`Mark`](#mark) \| `undefined`

What this package added the message for, or `undefined` if it didn't add it. For showing a stop in a UI.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `message` | [`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage) | A message from the state. |

#### Returns

[`Mark`](#mark) \| `undefined`

***

### modelCall()

> **modelCall**\<`T`\>(`call`, `messagesOf`, `options?`): `Promise`\<[`CutOff`](#cutoff) \| `T`\>

Runs a model. A stop ends it at once, and gives back the text that was streamed so far.

Most graphs want `reply` instead. **Give the model the config that `call` gets**, and not the one of your node.

#### Type Parameters

| Type Parameter |
| ------ |
| <a id="type-parameter-t-1"></a> `T` |

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `call` | (`config`) => `Promise`\<`T`\> | Calls the model with the config that it gets. |
| `messagesOf` | (`result`) => readonly [`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>[] | Finds the messages in what `call` returns. |
| `options?` | [`CallOptions`](#calloptions) | How long to wait for the model after a stop. |

#### Returns

`Promise`\<[`CutOff`](#cutoff) \| `T`\>

***

### note()

> **note**(`notices?`): [`HumanMessage`](https://reference.langchain.com/javascript/langchain-core/messages/HumanMessage)\<`MessageStructure`\<`MessageToolSet`\>\>[]

The note that the user stopped here. Empty if nobody did.

It has the same id in the whole run. So you can add it more than once, and `messagesStateReducer` keeps one.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `notices?` | `Partial`\<[`StopNotices`](#stopnotices)\> | Other texts for what the model is told after a stop. |

#### Returns

[`HumanMessage`](https://reference.langchain.com/javascript/langchain-core/messages/HumanMessage)\<`MessageStructure`\<`MessageToolSet`\>\>[]

***

### openInterrupts()

> **openInterrupts**\<`T`\>(`graph`, `config`): `Promise`\<[`OpenInterrupt`](#openinterrupt)\<`T`\>[]\>

The interrupts that nobody has resumed yet. After a crash, LangGraph itself also lists some that somebody has.

#### Type Parameters

| Type Parameter | Default type |
| ------ | ------ |
| <a id="type-parameter-t-2"></a> `T` | `unknown` |

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `graph` | [`Graph`](#graph) | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | `RunnableConfig` | The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`. |

#### Returns

`Promise`\<[`OpenInterrupt`](#openinterrupt)\<`T`\>[]\>

***

### repair()

> **repair**(`messages`, `options?`): `Promise`\<[`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>[] \| `null`\>

Gives every tool call its result, right after it. `null` means that nothing was missing.

An earlier run can leave calls without one: its worker was killed, it failed, or it asked something and got a new
message instead of resuming. With `checkpointer`, tools that had finished keep their real result. LangGraph saves
those, but drops them when new input arrives. That only works inside a graph.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `messages` | readonly [`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>[] | The messages of the state. |
| `options?` | [`RepairOptions`](#repairoptions) | The checkpointer, and what else you can set. |

#### Returns

`Promise`\<[`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>[] \| `null`\>

***

### reply()

> **reply**(`call`, `messages`, `options?`): `Promise`\<[`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>[]\>

The model node of a custom graph. Returns what to add to the messages.

```ts
const llm = async (state: typeof MessagesAnnotation.State) => ({
  messages: await reply((messages, config) => model.invoke(messages, config), state.messages, { checkpointer }),
});
```

**Give the model the config that the function gets**, and not the one of your node.

**Pass the messages of the state as they are.** Trim them or add a system message inside `call`, because a repair
saves the whole list again. The messages need LangGraph's `messagesStateReducer`.

It repairs the conversation first, if an earlier run broke off. After a stop, what it returns has no tool calls, so
the usual routing ends the turn. The text so far comes straight from the model, so clean it after `reply` and not
inside `call`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `call` | (`messages`, `config`) => `Promise`\<[`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>\> | Calls the model with the messages and the config that it gets. Trim them or add a system message in here. |
| `messages` | readonly [`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>[] | The messages of the state, all of them and unchanged. |
| `options?` | [`ReplyOptions`](#replyoptions) | The checkpointer, and what else you can set. |

#### Returns

`Promise`\<[`BaseMessage`](https://reference.langchain.com/javascript/langchain-core/messages/BaseMessage)\<`MessageStructure`\<`MessageToolSet`\>, `MessageType`\>[]\>

***

### resume()

> **resume**(`graph`, `values`, `config`, `options?`): `Promise`\<[`Command`](https://reference.langchain.com/javascript/langchain-langgraph/index/Command)\<`Record`\<`string`, [`JsonValue`](#jsonvalue)\>, `Record`\<`string`, `unknown`\>, `string`\>\>

Checks and saves resume values, and gives the input that resumes the graph.

**Use one lock for the thread around this and the run.** A second `resume` has to wait until that run ends.

```ts
const command = await resume(graph, { [pending.id]: "yes" }, config);
for await (const part of await graph.stream(command, { ...config, control: new Stop() })) { ... }
```

You can resume some of the interrupts. The others are open again when that run ends.

Throws `NotWaiting` if an interrupt isn't open any more, and `SharedTask` if the value could go to the wrong tool.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `graph` | [`Graph`](#graph) | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `values` | `Readonly`\<`Record`\<`string`, [`JsonValue`](#jsonvalue)\>\> | One resume value for each interrupt that you want to resume, by its id. The tool gets it as the result of `interrupt()`. |
| `config` | `RunnableConfig` | The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`. |
| `options?` | [`ResumeOptions`](#resumeoptions) | For tools that share a task. |

#### Returns

`Promise`\<[`Command`](https://reference.langchain.com/javascript/langchain-langgraph/index/Command)\<`Record`\<`string`, [`JsonValue`](#jsonvalue)\>, `Record`\<`string`, `unknown`\>, `string`\>\>

***

### setLogger()

> **setLogger**(`logger`): `void`

Sends everything that this package logs to your logger, instead of only the warnings to `console.warn`.

```ts
setLogger(console); // shows everything
```

It counts for the whole process, so call it once when your app starts. Your logger gets all levels, and decides
itself what to show.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `logger` | [`Logger`](#logger) \| `undefined` | Your logger. With `undefined`, only warnings are shown again, through `console.warn`. |

#### Returns

`void`

***

### stop()

> **stop**(`graph`, `config`, `options?`): `Promise`\<`boolean`\>

Stops what runs in a thread. Works on every server that uses the same checkpointer.

```ts
await stop(graph, { configurable: { thread_id: threadId } }, { runId });
```

The run needs a `Stop`, and sees this the next time it looks: after half a second, if you didn't change that.

With the `runId` that you gave to its `Stop`, it stops only that run, also if it hasn't begun yet. Without one, it
stops the latest run that has begun. If yours has ended and another one has begun, it stops that one.

**It resolves once the stop is saved, not once the run has ended.** Before you send the next message, wait for the
stream to end. If another process reads the stream, use `wait`:

```ts
await stop(graph, config, { runId, wait: 10_000 });
```

When that resolves, the run has ended and everything is saved. If it can't be sure in time, it throws an error with
the name `"TimeoutError"`. The stop is saved all the same, so you can call it again. It can't be sure about a run that
failed, was cancelled or hasn't begun, for example, even if nothing works any more. The Stopping guide has the whole
list.

Returns `false` if no model or tool was working when you called it. That isn't an error: the run is over, it's
between two steps, or it hasn't begun yet and stops as soon as it begins, if you passed its `runId`.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `graph` | [`Graph`](#graph) | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | `RunnableConfig` | The config of the thread, as you pass it to the graph: `{ configurable: { thread_id } }`. |
| `options?` | \{ `runId?`: `string`; `wait?`: `number`; \} | Which run to stop. |
| `options.runId?` | `string` | Stop only the run whose `Stop` has this `runId`. Without it, the latest run of the thread is stopped. |
| `options.wait?` | `number` | Resolve only when the run has ended, and wait up to this many milliseconds for that. Throws a `TimeoutError` if it can't be sure in time. Leave it out to resolve as soon as the stop is saved. |

#### Returns

`Promise`\<`boolean`\>

***

### stoppableTools()

> **stoppableTools**\<`T`\>(`tools`, `options?`): `T`[]

Makes tools stoppable. For the `ToolNode` of a custom graph:

```ts
new ToolNode(stoppableTools(tools))
```

#### Type Parameters

| Type Parameter |
| ------ |
| <a id="type-parameter-t-3"></a> `T` *extends* `Invokable` |

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `tools` | readonly `T`[] | The tools that you would give to the `ToolNode`. |
| `options?` | [`ToolCallOptions`](#toolcalloptions) | Other texts for the model, and how long to wait for a tool after a stop. |

#### Returns

`T`[]

***

### stopped()

> **stopped**(`config?`): `boolean`

Whether the user stopped this run. For your own nodes: the ones after a stop still run.

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `config?` | `LangGraphRunnableConfig`\<`Record`\<`string`, `any`\>\> | What LangGraph passes to a node or tool. It's only needed where there is no `AsyncLocalStorage`, and in a tool that doesn't run through this package. |

#### Returns

`boolean`

***

### toolCall()

> **toolCall**\<`T`\>(`call`, `run`, `options?`): `Promise`\<[`ToolMessage`](https://reference.langchain.com/javascript/langchain-core/messages/ToolMessage)\<`MessageStructure`\<`MessageToolSet`\>\> \| `T`\>

Runs a tool. A stop aborts the signal that `run` gets, and the run waits up to `stopTimeout` milliseconds for
the tool to end.

With a `ToolNode`, use `stoppableTools` instead. This is for tool nodes that you wrote yourself:

```ts
const result = await toolCall(call, (signal) => tool.invoke(call, { ...config, signal }));
```

A tool that ignores the signal is left behind. The model reads that it may or may not have taken effect.

#### Type Parameters

| Type Parameter |
| ------ |
| <a id="type-parameter-t-4"></a> `T` |

#### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `call` | \{ `id?`: `string`; `name`: `string`; \} | The tool call that the model made. |
| `call.id?` | `string` | Its id, which the result needs too. |
| `call.name` | `string` | The name of the tool. |
| `run` | (`signal`) => `Promise`\<`T`\> | Runs the tool. Pass the signal on to it. |
| `options?` | [`ToolCallOptions`](#toolcalloptions) | Other texts for the model, and how long to wait for the tool after a stop. |

#### Returns

`Promise`\<[`ToolMessage`](https://reference.langchain.com/javascript/langchain-core/messages/ToolMessage)\<`MessageStructure`\<`MessageToolSet`\>\> \| `T`\>

## Classes

### CutOff

A model call that a stop ended. `message` is the text so far, or `undefined` if there was none.

#### Constructors

##### Constructor

> **new CutOff**(`message`): [`CutOff`](#cutoff)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `message` | [`AIMessage`](https://reference.langchain.com/javascript/langchain-core/messages/AIMessage)\<`MessageStructure`\<`MessageToolSet`\>\> \| `undefined` | The text so far, or `undefined` if there was none. |

###### Returns

[`CutOff`](#cutoff)

#### Properties

##### message

> `readonly` **message**: [`AIMessage`](https://reference.langchain.com/javascript/langchain-core/messages/AIMessage)\<`MessageStructure`\<`MessageToolSet`\>\> \| `undefined`

The text so far, or `undefined` if there was none.

***

### NotWaiting

This interrupt isn't open any more: it was resumed already, or the conversation went on.

#### Extends

- `Error`

#### Constructors

##### Constructor

> **new NotWaiting**(`ids`): [`NotWaiting`](#notwaiting)

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `ids` | `Iterable`\<`string`\> |

###### Returns

[`NotWaiting`](#notwaiting)

###### Overrides

`Error.constructor`

#### Properties

##### ids

> `readonly` **ids**: `ReadonlySet`\<`string`\>

##### name

> **name**: `string` = `"NotWaiting"`

###### Overrides

`Error.name`

***

### SharedTask

Several unfinished tools share the interrupted task, so LangGraph may give the resume value to the wrong one.

#### Extends

- `Error`

#### Constructors

##### Constructor

> **new SharedTask**(): [`SharedTask`](#sharedtask)

###### Returns

[`SharedTask`](#sharedtask)

###### Overrides

`Error.constructor`

#### Properties

##### name

> **name**: `string` = `"SharedTask"`

###### Overrides

`Error.name`

***

### Stop

Makes one run stoppable. Make a new one for each run.

```ts
for await (const part of await graph.stream(input, { ...config, control: new Stop({ runId }) })) { ... }

await stop(graph, config, { runId }); // on any server. The stream then ends by itself
```

If you have the object at hand, its own `stop()` does the same without the checkpointer.

It's also a normal `RunControl`: `requestDrain()` still does what LangGraph says it does.

#### Extends

- [`RunControl`](https://reference.langchain.com/javascript/langchain-langgraph/index/RunControl)

#### Accessors

##### stopped

###### Get Signature

> **get** **stopped**(): `boolean`

Whether somebody stopped the run. After the stream has ended, it tells you whether it ended early.

###### Returns

`boolean`

#### Constructors

##### Constructor

> **new Stop**(`options?`): [`Stop`](#stop)

###### Parameters

| Parameter | Type | Description |
| ------ | ------ | ------ |
| `options?` | [`StopOptions`](#stopoptions) | How often it looks for a stop, and a name for the run. |

###### Returns

[`Stop`](#stop)

###### Overrides

`RunControl.constructor`

#### Methods

##### stop()

> **stop**(): `void`

Stop the run. It's fine to call it more than once, and before or after the run.

###### Returns

`void`

***

### ThreadBusy

Another run works in this thread. This one ended before its first model or tool call.

This isn't a lock: two runs that start at the same moment can miss each other.

#### Extends

- `Error`

#### Constructors

##### Constructor

> **new ThreadBusy**(`threadId`): [`ThreadBusy`](#threadbusy)

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `threadId` | `string` |

###### Returns

[`ThreadBusy`](#threadbusy)

###### Overrides

`Error.constructor`

#### Methods

##### \[hasInstance\]()

> `static` **\[hasInstance\]**(`value`): `boolean`

`createAgent` puts errors of a middleware into one of its own. `instanceof ThreadBusy` is true for that too.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `value` | `unknown` |

###### Returns

`boolean`

#### Properties

##### name

> **name**: `string` = `"ThreadBusy"`

###### Overrides

`Error.name`

## Interfaces

### CallOptions

What you can set for a model call.

#### Extended by

- [`ReplyOptions`](#replyoptions)
- [`ToolCallOptions`](#toolcalloptions)

#### Properties

| Property | Type | Description |
| ------ | ------ | ------ |
| <a id="property-stoptimeout"></a> `stopTimeout?` | `number` | How many milliseconds to wait, after a stop, for the model call or tool that was cut off to end. Then the run ends without it. 5000 if left out. Before a stop, there is no limit: they can take as long as they need. |

***

### Graph

A compiled graph, or an agent from `createAgent` or `createDeepAgent`.

#### Methods

##### getState()

> **getState**(`config`, `options?`): `Promise`\<`StateSnapshot`\>

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `config` | `RunnableConfig` |
| `options?` | \{ `subgraphs?`: `boolean`; \} |
| `options.subgraphs?` | `boolean` |

###### Returns

`Promise`\<`StateSnapshot`\>

#### Properties

| Property | Type |
| ------ | ------ |
| <a id="property-checkpointer"></a> `checkpointer?` | `boolean` \| [`BaseCheckpointSaver`](https://reference.langchain.com/javascript/langchain-langgraph-checkpoint/index/BaseCheckpointSaver)\<`number`\> |

***

### Logger

What `setLogger` takes. `console` is one, and so are most loggers that take the message first.

#### Methods

##### debug()

> **debug**(`message`, `fields`): `void`

Every step, for following one run.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `message` | `string` |
| `fields` | [`LogFields`](#logfields) |

###### Returns

`void`

##### info()

> **info**(`message`, `fields`): `void`

Stops, repairs and crashes.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `message` | `string` |
| `fields` | [`LogFields`](#logfields) |

###### Returns

`void`

##### warn()

> **warn**(`message`, `fields`): `void`

Something that you may have to look at.

###### Parameters

| Parameter | Type |
| ------ | ------ |
| `message` | `string` |
| `fields` | [`LogFields`](#logfields) |

###### Returns

`void`

***

### OpenInterrupt

An interrupt that nobody has resumed yet.

#### Type Parameters

| Type Parameter | Default type |
| ------ | ------ |
| <a id="type-parameter-t"></a> `T` | `unknown` |

#### Properties

| Property | Modifier | Type | Description |
| ------ | ------ | ------ | ------ |
| <a id="property-id"></a> `id` | `readonly` | [`InterruptId`](#interruptid) | What `resume` needs to know which one you mean. |
| <a id="property-value"></a> `value` | `readonly` | `T` | What the tool or node passed to `interrupt()`. |

***

### RepairOptions

What you can set for `repair`.

#### Extended by

- [`ReplyOptions`](#replyoptions)

#### Properties

| Property | Type | Description |
| ------ | ------ | ------ |
| <a id="property-checkpointer-1"></a> `checkpointer?` | [`BaseCheckpointSaver`](https://reference.langchain.com/javascript/langchain-langgraph-checkpoint/index/BaseCheckpointSaver)\<`number`\> | The graph's own checkpointer. With it, tools that had finished keep their real result. |
| <a id="property-messageskey"></a> `messagesKey?` | `string` | Where the graph keeps its messages. `"messages"` if left out. |
| <a id="property-notices"></a> `notices?` | `Partial`\<[`StopNotices`](#stopnotices)\> | Other texts for what the model is told after a stop. |

***

### ReplyOptions

What you can set for `reply`.

#### Extends

- [`RepairOptions`](#repairoptions)
- [`CallOptions`](#calloptions)

#### Properties

| Property | Type | Description | Inherited from |
| ------ | ------ | ------ | ------ |
| <a id="property-checkpointer-2"></a> `checkpointer?` | [`BaseCheckpointSaver`](https://reference.langchain.com/javascript/langchain-langgraph-checkpoint/index/BaseCheckpointSaver)\<`number`\> | The graph's own checkpointer. With it, tools that had finished keep their real result. | [`RepairOptions`](#repairoptions).[`checkpointer`](#property-checkpointer-1) |
| <a id="property-messageskey-1"></a> `messagesKey?` | `string` | Where the graph keeps its messages. `"messages"` if left out. | [`RepairOptions`](#repairoptions).[`messagesKey`](#property-messageskey) |
| <a id="property-notices-1"></a> `notices?` | `Partial`\<[`StopNotices`](#stopnotices)\> | Other texts for what the model is told after a stop. | [`RepairOptions`](#repairoptions).[`notices`](#property-notices) |
| <a id="property-stoptimeout-1"></a> `stopTimeout?` | `number` | How many milliseconds to wait, after a stop, for the model call or tool that was cut off to end. Then the run ends without it. 5000 if left out. Before a stop, there is no limit: they can take as long as they need. | [`CallOptions`](#calloptions).[`stopTimeout`](#property-stoptimeout) |

***

### ResumeOptions

What you can set for `resume`.

#### Properties

| Property | Type | Description |
| ------ | ------ | ------ |
| <a id="property-allowsharedtask"></a> `allowSharedTask?` | `boolean` | For tools that share a task and always interrupt in the same order. Turns off `SharedTask`. |

***

### StopNotices

What the model is told after a stop, in place of the results that are missing.

#### Properties

| Property | Type | Description |
| ------ | ------ | ------ |
| <a id="property-cutoff"></a> `cutOff` | `string` | For a tool call that the model was still writing. |
| <a id="property-note"></a> `note` | `string` \| `null` | A message at the end, which says that the user stopped the run. `null` leaves it out. |
| <a id="property-notrun"></a> `notRun` | `string` | For a tool that the model had asked for, and that never started. |
| <a id="property-unfinished"></a> `unfinished` | `string` | For a tool that was stopped while it worked. |
| <a id="property-waiting"></a> `waiting` | `string` | For a tool that waited at an interrupt when the user sent something else. |

***

### StopOptions

What you can give to a `Stop`.

#### Properties

| Property | Type | Description |
| ------ | ------ | ------ |
| <a id="property-checkevery"></a> `checkEvery?` | `number` \| `null` | How many milliseconds the run waits between two looks for a stop in the checkpointer. 500 if left out. With `null`, it doesn't look: only `Stop.stop()` stops it, and nobody sees that it runs. It then saves only that a tool in `neverRerun` starts. |
| <a id="property-runid"></a> `runId?` | `string` | A name for this run, such as an id that your client made up. Then `stop(graph, config, { runId })` stops only this run, also if the stop arrives before it has begun. Use a new one for each run. |

***

### ToolCallOptions

What you can set for a tool call.

#### Extends

- [`CallOptions`](#calloptions)

#### Extended by

- [`StoppableOptions`](middleware.md#stoppableoptions)

#### Properties

| Property | Type | Description | Inherited from |
| ------ | ------ | ------ | ------ |
| <a id="property-neverrerun"></a> `neverRerun?` | readonly `string`[] | Names of tools that `carryOn` must not run again if they may have worked before a crash. The model reads that they may or may not have taken effect. Use it with `durability: "sync"`, else a crash can lose the call itself, and the model asks for it again. | - |
| <a id="property-notices-2"></a> `notices?` | `Partial`\<[`StopNotices`](#stopnotices)\> | Other texts for what the model is told after a stop. | - |
| <a id="property-stoptimeout-2"></a> `stopTimeout?` | `number` | How many milliseconds to wait, after a stop, for the model call or tool that was cut off to end. Then the run ends without it. 5000 if left out. Before a stop, there is no limit: they can take as long as they need. | [`CallOptions`](#calloptions).[`stopTimeout`](#property-stoptimeout) |

## Type Aliases

### InterruptId

> **InterruptId** = `string` & `object`

The id of an interrupt, from `openInterrupts`.

#### Type Declaration

##### \_\_brand

> `readonly` **\_\_brand**: `"InterruptId"`

***

### JsonValue

> **JsonValue** = `string` \| `number` \| `boolean` \| `null` \| [`JsonValue`](#jsonvalue)[] \| \{\[`key`: `string`\]: [`JsonValue`](#jsonvalue); \}

What you can resume an interrupt with: anything that JSON can hold.

***

### LogFields

> **LogFields** = `Readonly`\<`Record`\<`string`, `unknown`\>\>

The details of a log line, such as `threadId`, `runId` and `tool`.

***

### Mark

> **Mark** = `"note"` \| `StandIn`

Why this package added a message: the note about the stop, or what stands in for a missing result.

## Variables

### DEFAULT\_NOTICES

> `const` **DEFAULT\_NOTICES**: `Readonly`\<[`StopNotices`](#stopnotices)\>

The texts that you get if you don't choose your own.
