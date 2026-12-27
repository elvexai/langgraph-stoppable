---
title: Python
---

## Stopping

### `Stop`

```python
class Stop(RunControl)

Stop(
    *,
    check_every: float | None = 0.5,
    run_id: str | None = None,
)
```

Makes one run stoppable. Make a new one for each run.

```python
async for part in graph.astream(input, config, control=Stop(run_id=run_id)): ...

await astop(graph, config, run_id=run_id)  # on any server. The stream then ends by itself
```

If you have the object at hand, `Stop.stop()` does the same without the checkpointer.

It's also a normal [`RunControl`](https://reference.langchain.com/python/langgraph/runtime/RunControl): `request_drain()` still does what LangGraph says it does.

| Argument | Description |
|---|---|
| `check_every` | How many seconds the run waits between two looks for a stop in the checkpointer. With `None`, it doesn't look: only `Stop.stop()` stops it, and nobody sees that it runs. It then saves only that a tool in `never_rerun` starts. |
| `run_id` | A name for this run, such as a UUID that your client made up. Then `astop(graph, config, run_id=...)` stops only this run, also if the stop arrives before it has begun. Use a new one for each run. |

Types: [`RunControl`](https://reference.langchain.com/python/langgraph/runtime/RunControl)

#### `Stop.stop`

```python
def stop() -> None
```

Stop the run. Safe from any thread, more than once, and before or after the run.

#### `Stop.stopped`

```python
stopped: bool
```

Whether somebody stopped the run. After the stream has ended, it tells you whether it ended early.

### `astop`

```python
async def astop(
    graph: Graph,
    config: RunnableConfig,
    *,
    run_id: str | None = None,
    wait: float | None = None,
) -> bool
```

Stop what runs in a thread. Works on every server that uses the same checkpointer.

```python
await astop(graph, {"configurable": {"thread_id": thread_id}}, run_id=run_id)
```

The run needs a [`Stop`](#stop), and sees this the next time it looks: after half a second, if you didn't change that.

With the `run_id` that you gave to its [`Stop`](#stop), it stops only that run, also if it hasn't begun yet. Without one,
it stops the latest run that has begun. If yours has ended and another one has begun, it stops that one.

**It returns once the stop is saved, not once the run has ended.** Before you send the next message, wait for the
stream to end. If another process reads the stream, use `wait`:

```python
await astop(graph, config, run_id=run_id, wait=10)
```

When that returns, the run has ended and everything is saved. If it can't be sure in time, it raises a
`TimeoutError`. The stop is saved all the same, so you can call it again. It can't be sure about a run that failed,
was cancelled or hasn't begun, for example, even if nothing works any more. The Stopping guide has the whole list.

Returns `False` if no model or tool was working when you called it. That isn't an error: the run is over, it's
between two steps, or it hasn't begun yet and stops as soon as it begins, if you passed its `run_id`.

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |
| `run_id` | Stop only the run whose [`Stop`](#stop) has this `run_id`. Without it, the latest run of the thread is stopped. |
| `wait` | Return only when the run has ended, and wait up to this many seconds for that. Raises a `TimeoutError` if it can't be sure in time. Leave it out to return as soon as the stop is saved. |

Types: [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `stop`

```python
def stop(
    graph: Graph,
    config: RunnableConfig,
    *,
    run_id: str | None = None,
    wait: float | None = None,
) -> bool
```

[`astop`](#astop) for sync graphs.

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |
| `run_id` | Stop only the run whose [`Stop`](#stop) has this `run_id`. Without it, the latest run of the thread is stopped. |
| `wait` | Return only when the run has ended, and wait up to this many seconds for that. Raises a `TimeoutError` if it can't be sure in time. Leave it out to return as soon as the stop is saved. |

Types: [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `ThreadBusy`

```python
class ThreadBusy(Exception)

ThreadBusy(thread_id: str)
```

Another run works in this thread. This one ended before its first model or tool call.

This isn't a lock: two runs that start at the same moment can miss each other.

### `stopped`

```python
def stopped(
    *,
    wait: float = 0,
) -> bool
```

Whether the user stopped this run. For your own nodes, and for tools that run in a thread.

```python
for row in rows:
    if stopped():
        return "Stopped early."
```

| Argument | Description |
|---|---|
| `wait` | Wait up to this many seconds for a stop. Use it instead of `time.sleep`, but not in async code: `asyncio.sleep` ends at a stop by itself. |

### `current_stop`

```python
def current_stop() -> Stop | None
```

The [`Stop`](#stop) of the run that this node or tool belongs to. `None` if it has none.

Types: [`Stop`](#stop)

## Middleware

In `langgraph_stoppable.middleware`. Everything else is in `langgraph_stoppable`.

### `StoppableMiddleware`

```python
class StoppableMiddleware(RepairMiddleware)

StoppableMiddleware(
    saver: BaseCheckpointSaver | None = None,
    *,
    notices: StopNotices = StopNotices(),
    stop_timeout: float = 5.0,
    never_rerun: Collection[str] = (),
)
```

Lets a [`Stop`](#stop) end the agent at any moment. **Put it last in the list of middleware.**

```python
agent = create_agent(model, tools, middleware=[..., StoppableMiddleware(saver)], checkpointer=saver)
```

A stop cuts off everything that comes after it, together with the model or tool: a middleware there that
removes personal data never sees the cut-off text, and one that logs tools never gets to its end.

| Argument | Description |
|---|---|
| `saver` | The agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their results when the user writes something else. |
| `notices` | Other texts for what the model is told after a stop. |
| `stop_timeout` | How many seconds to wait, after a stop, for the model call or tool that was cut off to end. Then the run ends without it. Before a stop, there is no limit: they can take as long as they need. |
| `never_rerun` | Names of tools that [`carry_on`](#carry_on) must not run again if they may have worked before a crash. The model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can lose the call itself, and the model asks for it again. |

Types: [`BaseCheckpointSaver`](https://reference.langchain.com/python/langgraph.checkpoint/checkpoint/base/BaseCheckpointSaver), [`RepairMiddleware`](#repairmiddleware), [`StopNotices`](#stopnotices)

### `deepagents_middleware`

```python
def deepagents_middleware(
    saver: BaseCheckpointSaver | None = None,
    *,
    notices: StopNotices = StopNotices(),
    stop_timeout: float = 5.0,
    never_rerun: Collection[str] = (),
) -> list[AgentMiddleware[Any, Any, Any]]
```

What to add at the end of [`create_deep_agent`](https://reference.langchain.com/python/deepagents/graph/create_deep_agent)'s middleware.

```python
create_deep_agent(model, middleware=[..., *deepagents_middleware(saver)], checkpointer=saver)
```

deepagents has a repair of its own that runs first, and tells the model that a tool didn't complete even if
it did. This replaces it.

| Argument | Description |
|---|---|
| `saver` | The agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their results when the user writes something else. |
| `notices` | Other texts for what the model is told after a stop. |
| `stop_timeout` | How many seconds to wait, after a stop, for the model call or tool that was cut off to end. Then the run ends without it. Before a stop, there is no limit: they can take as long as they need. |
| `never_rerun` | Names of tools that [`carry_on`](#carry_on) must not run again if they may have worked before a crash. The model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can lose the call itself, and the model asks for it again. |

Types: [`AgentMiddleware`](https://reference.langchain.com/python/langchain/agents/middleware/types/AgentMiddleware), [`BaseCheckpointSaver`](https://reference.langchain.com/python/langgraph.checkpoint/checkpoint/base/BaseCheckpointSaver), [`StopNotices`](#stopnotices)

### `RepairMiddleware`

```python
class RepairMiddleware(AgentMiddleware)

RepairMiddleware(
    saver: BaseCheckpointSaver | None = None,
    *,
    notices: StopNotices = StopNotices(),
)
```

Only repairs what an earlier run left. [`StoppableMiddleware`](#stoppablemiddleware) does this too.

| Argument | Description |
|---|---|
| `saver` | The agent's own checkpointer. Without it, tools that finished beside an open interrupt lose their results when the user writes something else. |
| `notices` | Other texts for what the model is told after a stop. |

Types: [`AgentMiddleware`](https://reference.langchain.com/python/langchain/agents/middleware/types/AgentMiddleware), [`BaseCheckpointSaver`](https://reference.langchain.com/python/langgraph.checkpoint/checkpoint/base/BaseCheckpointSaver), [`StopNotices`](#stopnotices)

## Custom LangGraph graphs

### `areply`

```python
async def areply(
    call: Callable[[list[BaseMessage]], Awaitable[BaseMessage]],
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = 'messages',
    notices: StopNotices = StopNotices(),
    stop_timeout: float = 5.0,
) -> list[BaseMessage]
```

The model node of a custom graph. Returns what to add to the messages. [`reply`](#reply) is for sync nodes.

```python
async def llm(state):
    return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}
```

**Pass the messages of the state as they are.** Trim them or add a system message inside `call`, because a repair
saves the whole list again. The messages need LangGraph's [`add_messages`](https://reference.langchain.com/python/langgraph/graph/message/add_messages).

It repairs the conversation first, if an earlier run broke off. After a stop, what it returns has no tool calls,
so the usual routing ends the turn. The text so far comes straight from the model, so clean it after [`reply`](#reply)
and not inside `call`.

| Argument | Description |
|---|---|
| `call` | Calls the model with the messages that it gets. Trim them or add a system message in here. |
| `messages` | The messages of the state, all of them and unchanged. |
| `saver` | The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their real result. |
| `messages_key` | Where the graph's state has the messages. |
| `notices` | Other texts for what the model is told after a stop. |
| `stop_timeout` | How many seconds to wait, after a stop, for the cancelled model call to end. Usually that takes no time at all. Before a stop, there is no limit: a model can take as long as it needs. |

Types: [`BaseCheckpointSaver`](https://reference.langchain.com/python/langgraph.checkpoint/checkpoint/base/BaseCheckpointSaver), [`BaseMessage`](https://reference.langchain.com/python/langchain-core/messages/base/BaseMessage), [`StopNotices`](#stopnotices)

### `reply`

```python
def reply(
    call: Callable[[list[BaseMessage]], BaseMessage],
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = 'messages',
    notices: StopNotices = StopNotices(),
) -> list[BaseMessage]
```

The model node of a custom graph. Returns what to add to the messages. [`areply`](#areply) is for async nodes.

```python
def llm(state):
    return {"messages": reply(model.invoke, state["messages"], saver=saver)}
```

**Pass the messages of the state as they are.** Trim them or add a system message inside `call`, because a repair
saves the whole list again. The messages need LangGraph's [`add_messages`](https://reference.langchain.com/python/langgraph/graph/message/add_messages).

It repairs the conversation first, if an earlier run broke off. After a stop, what it returns has no tool calls,
so the usual routing ends the turn. The text so far comes straight from the model, so clean it after `reply`
and not inside `call`.

| Argument | Description |
|---|---|
| `call` | Calls the model with the messages that it gets. Trim them or add a system message in here. |
| `messages` | The messages of the state, all of them and unchanged. |
| `saver` | The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their real result. |
| `messages_key` | Where the graph's state has the messages. |
| `notices` | Other texts for what the model is told after a stop. |

Types: [`BaseCheckpointSaver`](https://reference.langchain.com/python/langgraph.checkpoint/checkpoint/base/BaseCheckpointSaver), [`BaseMessage`](https://reference.langchain.com/python/langchain-core/messages/base/BaseMessage), [`StopNotices`](#stopnotices)

### `atool_call`

```python
async def atool_call(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], Awaitable[ToolResult]],
    *,
    notices: StopNotices = StopNotices(),
    stop_timeout: float = 5.0,
    never_rerun: Collection[str] = (),
) -> ToolResult
```

Run a tool in an async graph. A stop cancels it, and waits up to `stop_timeout` seconds for it to end.

```python
ToolNode(tools, wrap_tool_call=tool_call, awrap_tool_call=atool_call)
```

A sync tool runs in a thread, which can't be cancelled. It can check [`stopped()`](#stopped) and end early, and the model
reads what it returns. A tool that hasn't ended by then is left behind. The model reads that it may or
may not have taken effect.

| Argument | Description |
|---|---|
| `request` | What [`ToolNode`](https://reference.langchain.com/python/langgraph.prebuilt/prebuilt/tool_node/ToolNode) passes on: the tool call, the tool and the state. |
| `handler` | Runs the tool. [`ToolNode`](https://reference.langchain.com/python/langgraph.prebuilt/prebuilt/tool_node/ToolNode) passes this on too. |
| `notices` | Other texts for what the model is told after a stop. |
| `stop_timeout` | How many seconds to wait, after a stop, for the tool to end. Then the run ends without it. Before a stop, there is no limit: a tool can take as long as it needs. |
| `never_rerun` | Names of tools that [`carry_on`](#carry_on) must not run again if they may have worked before a crash. The model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can lose the call itself, and the model asks for it again. |

Types: [`StopNotices`](#stopnotices), [`ToolCallRequest`](https://reference.langchain.com/python/langgraph.prebuilt/prebuilt/tool_node/ToolCallRequest)

### `tool_call`

```python
def tool_call(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolResult],
    *,
    notices: StopNotices = StopNotices(),
    stop_timeout: float = 5.0,
    never_rerun: Collection[str] = (),
) -> ToolResult
```

Run a tool in a sync graph. After a stop, the run waits for it for up to `stop_timeout` seconds.

```python
ToolNode(tools, wrap_tool_call=tool_call, awrap_tool_call=atool_call)
```

A tool that checks [`stopped()`](#stopped) can end early, and the model reads what it returns. One that doesn't is left
behind, and the model reads that it may or may not have taken effect.

| Argument | Description |
|---|---|
| `request` | What [`ToolNode`](https://reference.langchain.com/python/langgraph.prebuilt/prebuilt/tool_node/ToolNode) passes on: the tool call, the tool and the state. |
| `handler` | Runs the tool. [`ToolNode`](https://reference.langchain.com/python/langgraph.prebuilt/prebuilt/tool_node/ToolNode) passes this on too. |
| `notices` | Other texts for what the model is told after a stop. |
| `stop_timeout` | How many seconds to wait, after a stop, for the tool to end. Then the run ends without it. Before a stop, there is no limit: a tool can take as long as it needs. |
| `never_rerun` | Names of tools that [`carry_on`](#carry_on) must not run again if they may have worked before a crash. The model reads that they may or may not have taken effect. Use it with `durability="sync"`, else a crash can lose the call itself, and the model asks for it again. |

Types: [`StopNotices`](#stopnotices), [`ToolCallRequest`](https://reference.langchain.com/python/langgraph.prebuilt/prebuilt/tool_node/ToolCallRequest)

### `amodel_call`

```python
async def amodel_call(
    call: Callable[[], Awaitable[ResultT]],
    messages_of: Callable[[ResultT], Sequence[BaseMessage]],
    *,
    stop_timeout: float = 5.0,
) -> ResultT | CutOff
```

Run a model. A stop ends it at once, and gives back the text that was streamed so far.

Most graphs want [`areply`](#areply) instead.

| Argument | Description |
|---|---|
| `call` | Calls the model. |
| `messages_of` | Finds the messages in what `call` returns. |
| `stop_timeout` | How many seconds to wait, after a stop, for the cancelled model call to end. Usually that takes no time at all. Before a stop, there is no limit: a model can take as long as it needs. |

Types: [`BaseMessage`](https://reference.langchain.com/python/langchain-core/messages/base/BaseMessage), [`CutOff`](#cutoff)

### `model_call`

```python
def model_call(
    call: Callable[[], ResultT],
    messages_of: Callable[[ResultT], Sequence[BaseMessage]],
) -> ResultT | CutOff
```

Run a model. A stop gives back the text that was streamed so far, at once.

Most graphs want [`reply`](#reply) instead.

| Argument | Description |
|---|---|
| `call` | Calls the model. |
| `messages_of` | Finds the messages in what `call` returns. |

Types: [`BaseMessage`](https://reference.langchain.com/python/langchain-core/messages/base/BaseMessage), [`CutOff`](#cutoff)

### `CutOff`

```python
class CutOff:
    message: AIMessage | None
```

A model call that a stop ended.

| Field | Description |
|---|---|
| `message` | The text so far, or `None` if there was none. |

Types: [`AIMessage`](https://reference.langchain.com/python/langchain-core/messages/ai/AIMessage)

### `arepair`

```python
async def arepair(
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = 'messages',
    notices: StopNotices = StopNotices(),
) -> list[BaseMessage] | None
```

[`repair`](#repair) for async graphs.

| Argument | Description |
|---|---|
| `messages` | The messages of the state. |
| `saver` | The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their real result. |
| `messages_key` | Where the graph's state has the messages. |
| `notices` | Other texts for what the model is told after a stop. |

Types: [`BaseCheckpointSaver`](https://reference.langchain.com/python/langgraph.checkpoint/checkpoint/base/BaseCheckpointSaver), [`BaseMessage`](https://reference.langchain.com/python/langchain-core/messages/base/BaseMessage), [`StopNotices`](#stopnotices)

### `repair`

```python
def repair(
    messages: Sequence[BaseMessage],
    *,
    saver: BaseCheckpointSaver | None = None,
    messages_key: str = 'messages',
    notices: StopNotices = StopNotices(),
) -> list[BaseMessage] | None
```

Give every tool call its result, right after it. `None` means that nothing was missing.

An earlier run can leave calls without one: its worker was killed, it failed, or it asked something and got
a new message instead of resuming. With `saver`, tools that had finished keep their real result. LangGraph
saves those, but drops them when new input arrives. That only works inside a graph.

[`arepair`](#arepair) is for async graphs.

| Argument | Description |
|---|---|
| `messages` | The messages of the state. |
| `saver` | The graph's own checkpointer. With it, tools that had finished in a run that broke off keep their real result. |
| `messages_key` | Where the graph's state has the messages. |
| `notices` | Other texts for what the model is told after a stop. |

Types: [`BaseCheckpointSaver`](https://reference.langchain.com/python/langgraph.checkpoint/checkpoint/base/BaseCheckpointSaver), [`BaseMessage`](https://reference.langchain.com/python/langchain-core/messages/base/BaseMessage), [`StopNotices`](#stopnotices)

### `note`

```python
def note(notices: StopNotices = StopNotices()) -> list[HumanMessage]
```

The note that the user stopped here. Empty if nobody did.

It has the same id in the whole run. So you can add it more than once, and [`add_messages`](https://reference.langchain.com/python/langgraph/graph/message/add_messages) keeps one.

| Argument | Description |
|---|---|
| `notices` | Other texts for what the model is told after a stop. |

Types: [`HumanMessage`](https://reference.langchain.com/python/langchain-core/messages/human/HumanMessage), [`StopNotices`](#stopnotices)

## Human-in-the-loop

### `aopen_interrupts`

```python
async def aopen_interrupts(
    graph: Graph,
    config: RunnableConfig,
) -> list[OpenInterrupt]
```

[`open_interrupts`](#open_interrupts) for async graphs.

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |

Types: [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`OpenInterrupt`](#openinterrupt), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `open_interrupts`

```python
def open_interrupts(
    graph: Graph,
    config: RunnableConfig,
) -> list[OpenInterrupt]
```

The interrupts that nobody has resumed yet. After a crash, LangGraph itself also lists some that somebody has.

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |

Types: [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`OpenInterrupt`](#openinterrupt), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `aresume`

```python
async def aresume(
    graph: Graph,
    values: ResumeValues,
    config: RunnableConfig,
    *,
    allow_shared_task: bool = False,
) -> Command[Any]
```

[`resume`](#resume) for async graphs.

**Use one lock for the thread around this and the run.** A second `aresume` has to wait until that run ends.

```python
command = await aresume(graph, {pending.id: "yes"}, config)
async for part in graph.astream(command, config, control=Stop()): ...
```

You can resume some of the interrupts. The others are open again when that run ends.

Raises [`NotWaiting`](#notwaiting) if an interrupt isn't open any more, and [`SharedTask`](#sharedtask) if the value could go to the wrong tool.

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `values` | One resume value for each interrupt that you want to resume, by its id. The tool gets it as the result of [`interrupt()`](https://reference.langchain.com/python/langgraph/types/interrupt). |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |
| `allow_shared_task` | Set this for tools that share a task and always interrupt in the same order. Turns off [`SharedTask`](#sharedtask). |

Types: [`Command`](https://reference.langchain.com/python/langgraph/types/Command), [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `resume`

```python
def resume(
    graph: Graph,
    values: ResumeValues,
    config: RunnableConfig,
    *,
    allow_shared_task: bool = False,
) -> Command[Any]
```

Check and save resume values, and get the input that resumes the graph.

**Use one lock for the thread around this and the run.** A second `resume` has to wait until that run ends.

```python
command = resume(graph, {pending.id: "yes"}, config)
for part in graph.stream(command, config, control=Stop()): ...
```

You can resume some of the interrupts. The others are open again when that run ends.

Raises [`NotWaiting`](#notwaiting) if an interrupt isn't open any more, and [`SharedTask`](#sharedtask) if the value could go to the wrong tool.

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `values` | One resume value for each interrupt that you want to resume, by its id. The tool gets it as the result of [`interrupt()`](https://reference.langchain.com/python/langgraph/types/interrupt). |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |
| `allow_shared_task` | Set this for tools that share a task and always interrupt in the same order. Turns off [`SharedTask`](#sharedtask). |

Types: [`Command`](https://reference.langchain.com/python/langgraph/types/Command), [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `acarry_on`

```python
async def acarry_on(
    graph: Graph,
    config: RunnableConfig,
) -> Command[Any] | None
```

[`carry_on`](#carry_on) for async graphs. As there, tools that were working when the worker died run again.

```python
async for part in graph.astream(await acarry_on(graph, config), config, control=Stop()): ...
```

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |

Types: [`Command`](https://reference.langchain.com/python/langgraph/types/Command), [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `carry_on`

```python
def carry_on(
    graph: Graph,
    config: RunnableConfig,
) -> Command[Any] | None
```

The input that makes a run go on whose worker died. Use it instead of `None`.

```python
for part in graph.stream(carry_on(graph, config), config, control=Stop()): ...
```

With `None`, LangGraph can ask again what the user had decided just before the crash. And if the user had stopped
that run, it would go on anyway. With this, it only saves that it was stopped.

**Tools that were working when the worker died run again from their start**, as always in LangGraph. If one of them
can't safely run twice, name it in the `never_rerun` of [`StoppableMiddleware`](#stoppablemiddleware), or send a new message instead. The
model then reads that it may or may not have taken effect.

| Argument | Description |
|---|---|
| `graph` | The compiled graph or agent that you run, or one that was built the same way. It needs a checkpointer. |
| `config` | The config of the thread, as you pass it to the graph: `{"configurable": {"thread_id": ...}}`. |

Types: [`Command`](https://reference.langchain.com/python/langgraph/types/Command), [`Graph`](https://reference.langchain.com/python/langgraph/pregel/main/Pregel), [`RunnableConfig`](https://reference.langchain.com/python/langchain-core/runnables/config/RunnableConfig)

### `OpenInterrupt`

```python
class OpenInterrupt:
    id: InterruptId
    value: Any
```

An interrupt that nobody has resumed yet.

| Field | Description |
|---|---|
| `id` | What [`resume`](#resume) needs to know which one you mean. |
| `value` | What the tool or node passed to [`interrupt()`](https://reference.langchain.com/python/langgraph/types/interrupt). |

### `NotWaiting`

```python
class NotWaiting(Exception)

NotWaiting(ids: set[str])
```

This interrupt isn't open any more: it was resumed already, or the conversation went on.

### `SharedTask`

```python
class SharedTask(Exception)
```

Several unfinished tools share the interrupted task, so LangGraph may give the resume value to the wrong one.

Give each call a task of its own: `Send("tools", [call])` for each call, or [`create_agent`](https://reference.langchain.com/python/langchain/agents/factory/create_agent).

## What the model is told

### `StopNotices`

```python
class StopNotices:
    unfinished: str = 'Stopped before it finished. It may or may not have taken effect.'
    waiting: str = "Not finished: it was waiting for the user's approval, and the conversation went on without it."
    not_run: str = 'Not run: stopped before this call started.'
    cut_off: str = 'Not run: the arguments were cut off.'
    note: str | None = '[The user stopped you here.]'
```

What the model is told after a stop, in place of the results that are missing.

| Field | Description |
|---|---|
| `unfinished` | For a tool that was stopped while it worked. |
| `waiting` | For a tool that waited at an interrupt when the user sent something else. |
| `not_run` | For a tool that the model had asked for, and that never started. |
| `cut_off` | For a tool call that the model was still writing. |
| `note` | A message at the end, which says that the user stopped the run. `None` leaves it out. |

### `mark_of`

```python
def mark_of(message: BaseMessage) -> Mark | None
```

What this package added the message for, or `None` if it didn't add it. For showing a stop in a UI.

| Argument | Description |
|---|---|
| `message` | A message from the state. |

Types: [`BaseMessage`](https://reference.langchain.com/python/langchain-core/messages/base/BaseMessage), [`Mark`](#mark)

### `Mark`

```python
Mark = Literal['note', 'unfinished', 'waiting', 'not_run', 'cut_off']
```
