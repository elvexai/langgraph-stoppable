# Design

Why this package is built the way it is, for people who change it. How to use it is in the [docs](content/index.mdx), and what it can't do in [Limitations](content/limitations.mdx).

"Measured" means that a script showed it. Many of those scripts tested prototypes, and aren't in this repository. The tests in `python/tests/` and `js/test/` check the packages themselves. Names are the Python ones. TypeScript has the same functions without the `a` for async.

## The problem

Cancelling a LangGraph stream is one line. Continuing afterwards is the hard part. If you cancel a run and simply send a new message, these go wrong:

- A tool call has no result, and providers refuse the conversation from then on.
- The text people saw on screen was never saved, so the model doesn't know that it said it.
- Of three parallel tools, two had finished. LangGraph drops their saved results when new input arrives.
- A tool did change something. The model isn't told, so it does it again.
- Half-written thinking, arguments or response ids are saved, and break a later request.

**Measured:** 1,313 of 2,685 test conversations (49%) ended in one of these states.

## What it promises

Once a stopped run has ended, and again before every new message:

1. **Every tool call has exactly one result**, right after its message and in the order of the calls.
2. **A finished tool keeps its real result**, including state that it returned with `Command(update=...)`.
3. **An unfinished tool is only called "not run" if that's known.** Otherwise the model reads that it may have taken effect.
4. **The text people saw is in the conversation, once**, with the message id that was streamed.
5. **No half-written thinking, call or id is saved.** Finished messages stay exactly as the provider sent them.
6. **Stopping twice, or just as the run ends, is harmless.**
7. **A closed browser isn't a stop.** Only `astop()`, `stop()` and `Stop.stop()` stop a run.
8. **Nothing that needs approval runs without it**, whatever was stopped, crashed or sent twice.

## How a stop works

**The package ends the running model and tool calls from inside, and the graph then finishes normally.** So every message gets into the conversation through the graph's own nodes, and nothing edits saved state.

| | What it does |
|---|---|
| `Stop` | One for each run. A subclass of LangGraph's `RunControl`, passed as `control=` |
| `areply` | A whole model node: repairs old messages, runs the model, and keeps the text so far when a stop cuts it off |
| `atool_call` | Runs one tool. A stop cancels it. If it doesn't end in time, it's left behind, and the model reads that it may have taken effect |
| `repair` | Gives every open tool call a result, before a model sees the messages |
| `stopped` | For nodes and tools that check for a stop themselves |

The middleware is a thin layer on the same code. In a custom graph you use them directly:

```python
from langchain_core.messages import BaseMessage
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langgraph_stoppable import areply, atool_call


async def llm(state: MessagesState) -> dict[str, list[BaseMessage]]:
    return {"messages": await areply(model.ainvoke, state["messages"], saver=saver)}


graph.add_node("llm", llm)
graph.add_node("tools", ToolNode(tools, awrap_tool_call=atool_call))
```

### Why `control`?

`control` is a public argument of LangGraph, meant for a graceful shutdown: `request_drain()` lets the current step finish, and the run can continue later. `Stop` only adds to it, so draining still works.

Nodes find the `Stop` through `runtime.control`. LangGraph doesn't promise to hand back the same object, so `test_contracts.py` and `contracts.test.ts` fail if that ever changes.

### Why the middleware goes last

What comes after it in the list is cut off together with the model or tool. If that is middleware that removes personal data, the cut-off text is saved uncleaned. There is no automatic check, because it would need private names of LangChain and raise false alarms with deepagents.

## Repair

### Cut-off replies

Only the visible text is saved, as a plain string with its streamed id. That was the one form that every adapter we tried sent cleanly. If there is no text, nothing is saved, because providers refuse empty replies.

| Dropped | Why |
|---|---|
| Thinking | Anthropic signs a block when it ends, so a cut-off one has no signature |
| Tool calls | LangChain repairs cut-off JSON while it streams. `{"path": "/tmp/f` becomes a call for `/tmp/f`, which looks valid |
| Response and item ids | They point to a response that OpenAI never finished |
| The provider's own tools, such as web search | The call may have no result |
| Citations and other metadata | They describe blocks that no longer exist |

### Tool results

| What is known | What the model reads |
|---|---|
| It finished | Its real result |
| It started, or nobody knows | It may or may not have taken effect |
| This run asked for it, and it never started | It wasn't run |
| It waited for approval | It waited for approval, and the conversation went on without it |
| Its arguments were cut off | It wasn't run |

"Not run" needs proof. A run only knows about its own calls, so it never says that about a call from an earlier run.

A repaired result has a fixed id, so repairing twice adds nothing. Some models use the same call ids in every turn, so results are matched by turn.

### Never rewrite what a model has read

Any change to earlier messages loses the provider's prompt cache, and some models refuse the request. So a repair happens once, when the message is saved, and mostly adds to the end. The list is only rewritten if a result is missing in the middle, and then the conversation was already unusable.

## Approvals

A wrong decision here doesn't break a conversation, it pays someone. `aresume` exists because LangGraph's `Command(resume=...)` has three problems:

1. **In a shared task, a yes can reach the wrong call.** LangGraph matches decisions to interrupts by the order in which they were asked. In a `ToolNode`, parallel tools share one task and can ask in another order the second time. **Measured:** you approve paying Ann, and Bob is paid. `aresume` raises `SharedTask` instead. `create_agent` and `Send` give each call its own task, and don't have this problem.
2. **A decision is only saved when the tool asks again, ends or fails.** After a crash before that, the question comes back, although the payment may have gone out. So `aresume` saves decisions first.
3. **After a crash, LangGraph lists interrupts that were already resumed.** A second decision would then reach the next interrupt of the same tool. So each decision is saved under an id made from its interrupt, the first one wins, and later ones get `NotWaiting`.

`aresume` returns the input for LangGraph's own `astream`. So there is no second way to run a graph.

## Persistence

A stop often arrives at another server than the one with the run. It travels through the checkpointer, because all servers share it already. There are no tables of our own. [Persistence](content/guides/persistence.mdx) shows the rows.

A run counts as working **only while a model or tool call is active**, because LangGraph doesn't tell us when a run has ended with an error or an interrupt:

1. Before a call, the run saves that it works, and looks for a stop. So nothing starts after a stop between two steps.
2. During the call, it looks every half second, and renews its row every 2 seconds.
3. After the call, it saves that nothing works.

| Case | What happens |
|---|---|
| The stop comes before the run has begun | With a `run_id`, it's saved in a namespace of its own, and the run looks there right after it has saved itself. Whichever comes second sees the other |
| A second run starts in the same thread | It watches the row of the first. If that is renewed, it raises `ThreadBusy`. If not for 6 seconds, the first server is dead. This never compares the clocks of two servers |
| The server dies, and the user had stopped the run | The input from `acarry_on` says so, and the run starts stopped |
| The checkpointer fails | The run goes on and tries again |

`ThreadBusy` is not a lock. Two runs that start at the same moment can miss each other. The package can't prevent that, because it doesn't control your database. So the app needs [a lock for each thread](content/guides/production.mdx#one-run-at-a-time).

The message queue isn't part of the package either. People see, edit and reorder it, so it belongs to the app.

## What we decided against

| | Why not |
|---|---|
| Cancel the graph from outside, then repair | It works without changes to a graph, but needs private parts of LangGraph and a copy of `astream`. It was the first prototype |
| A drop-in graph, `graph = stoppable(graph)` | It has to copy every method of LangGraph's graph class |
| A checkpointer that wraps yours | It can block late saves, but can't end a run or see half a reply |
| Only `repair(messages)` before each model call | It loses the text on screen, and can't tell what ran |
| Redis for stops | One more service to run. The checkpointer takes 0.3 seconds for a typical stop |

## What to watch in LangGraph and LangChain

If the first two land, parts of this package can go.

- [langgraph#9617](https://github.com/langchain-ai/langgraph/issues/9617): a cancel handler
- [langchain#41733](https://github.com/langchain-ai/langchain/issues/41733): `on_cancel` for middleware
- [langgraph#5672](https://github.com/langchain-ai/langgraph/issues/5672): output since the last save is lost
- [langgraph#9487](https://github.com/langchain-ai/langgraph/issues/9487): finished parallel results are dropped
