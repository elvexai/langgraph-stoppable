# Demo

The same agent, stopped in three ways: by cancelling the run, with LangGraph's `RunControl`, and with `langgraph-stoppable`. What you send goes to all of them, and Stop stops all of them.

You need [uv](https://docs.astral.sh/uv/). In this folder, run:

```bash
uv run app.py
```

Then open http://localhost:8765. The links at the top are the three examples. Each has its first message already there. In the last one, nothing is stopped, so it only shows LangGraph with and without the package.

## What to try

| Example | When | Then send |
|---|---|---|
| Stop while it writes | Stop when Sunday gets too much | Too much! Keep Saturday, but make Sunday slower. |
| Stop while tools work | Stop when Ana's flight is booked and Sam's isn't | Wrong dates! What's booked? |
| Write instead of approving | The agent asks for your OK. Don't stop | Actually, make it Friday. |

After each run, the page shows what is saved. That's also what the model gets to read next.

## What is real

The model is [a fake one from LangChain](https://reference.langchain.com/python/langchain-core/language_models/fake_chat_models/FakeListChatModel), so the demo is free and needs no API key. Its replies are scripted. It picks one from the messages that it gets, and doesn't know which side is asking. It also refuses a chat in which a tool call has no result, as OpenAI, Anthropic and others do.

The tools don't book anything. The agents, the stops and what is saved are real.

## With a real model

Add the package of the provider, and the name of the model. With your `ANTHROPIC_API_KEY` set:

```bash
uv run --with langchain-anthropic app.py anthropic:claude-haiku-5-5
```

Now you can write anything, and errors come from the provider. The replies are different each time, and each one costs a little. The demo can't approve a booking, so write something else instead.

## The code

- [`app.py`](app.py): the tools, the fake model, the agents and the web app. The agents differ in one line of middleware. The other differences are the `control` that `run` passes, and what each side does to stop.
- [`index.html`](index.html): the page.
- [`pictures.py`](pictures.py): takes the pictures for the readme and the docs. While the demo runs, `uv run pictures.py` in another terminal. It needs Chrome.
