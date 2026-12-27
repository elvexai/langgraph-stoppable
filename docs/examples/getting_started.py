# #region all
import asyncio
import uuid

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from langgraph_stoppable import Stop, astop
from langgraph_stoppable.middleware import StoppableMiddleware

saver = InMemorySaver()  # In production, use a persistent checkpointer, such as Postgres.

agent = create_agent(
    "anthropic:claude-haiku-5-5",  # Needs langchain-anthropic and ANTHROPIC_API_KEY. Any other model works too.
    middleware=[
        # Your other middleware goes here.
        StoppableMiddleware(saver),  # Always last.
    ],
    checkpointer=saver,  # The same one that StoppableMiddleware gets.
)
config = {"configurable": {"thread_id": "1"}}


async def send(text: str, run_id: str) -> None:
    async for token, _ in agent.astream(
        {"messages": [("user", text)]},
        config,
        control=Stop(run_id=run_id),  # This is what makes the run stoppable. Make a new one for each run.
        stream_mode="messages",
    ):
        print(token.text, end="", flush=True)


async def stop_soon(run_id: str) -> None:
    await asyncio.sleep(2)
    # With a checkpointer that all servers share, you can call this on any of them, even before the run has begun.
    await astop(agent, config, run_id=run_id)


async def main() -> None:
    run_id = str(uuid.uuid4())  # In a web app, the page makes this up, so that it can stop the run right away.
    # The stream ends by itself after the stop. Always wait for that before you send the next message.
    await asyncio.gather(send("Tell me a long story about a lighthouse.", run_id), stop_soon(run_id))

    print("\n\n--- next message ---\n")
    await send("What was the last thing you told me?", str(uuid.uuid4()))


if __name__ == "__main__":
    asyncio.run(main())
# #endregion all
