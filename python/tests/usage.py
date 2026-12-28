"""Notes what each reply of a real model used, for `scripts/costs.py`."""

import json
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

FILE = Path(__file__).parent.parent / "usage.jsonl"


class Usage(BaseCallbackHandler):
    """A reply that was cut off never ends. Several processes write at once, so each line goes in whole."""

    def __init__(self, provider: str, model: str, file: Path = FILE) -> None:
        self.about, self.file = {"provider": provider, "model": model}, file

    def _note(self, **numbers: int) -> None:
        with self.file.open("a") as file:
            file.write(json.dumps({**self.about, **numbers}) + "\n")

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        self._note(started=1)

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        reply = response.generations[0][0]
        if isinstance(reply, ChatGeneration) and isinstance(reply.message, AIMessage):
            if used := reply.message.usage_metadata:
                cached = used.get("input_token_details", {}).get("cache_read", 0)
                self._note(ended=1, input=used["input_tokens"], cached=cached, output=used["output_tokens"])
