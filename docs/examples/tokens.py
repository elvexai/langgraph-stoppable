from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, LLMResult
from langgraph.graph.state import CompiledStateGraph

from langgraph_stoppable import Stop


# #region count
class TokenCount(BaseCallbackHandler):
    """Guesses while a reply is written. Then the numbers of the provider replace the guess, if it gives any."""

    run_inline = True  # so that no text is missing when the run stops

    def __init__(self) -> None:
        self.input: dict[UUID, float] = {}  # for each model call
        self.output: dict[UUID, float] = {}

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any
    ) -> None:
        self.input[run_id] = count_tokens_approximately(messages[0])
        self.output[run_id] = 0

    def on_llm_new_token(self, token: Any, *, chunk: Any = None, run_id: UUID, **kwargs: Any) -> None:
        if isinstance(chunk, ChatGenerationChunk):
            self.output[run_id] += len(chunk.message.text) / 4  # a token has about 4 characters in English

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        reply = response.generations[0][0]
        if not isinstance(reply, ChatGeneration) or not isinstance(reply.message, AIMessage):
            return
        if usage := reply.message.usage_metadata:
            self.input[run_id] = usage["input_tokens"]
            self.output[run_id] = usage["output_tokens"]
        else:
            self.output[run_id] = len(reply.message.text) / 4  # it may have come in one piece


async def send(agent: CompiledStateGraph, thread_id: str, text: str, control: Stop) -> tuple[int, int]:
    """Gives the input and output tokens of this run, also if it was stopped."""
    count = TokenCount()
    async for _ in agent.astream(
        {"messages": [("user", text)]},
        {"configurable": {"thread_id": thread_id}, "callbacks": [count]},
        control=control,
        stream_mode="messages",
    ):
        ...  # show it on the page
    return round(sum(count.input.values())), round(sum(count.output.values()))


# #endregion count
