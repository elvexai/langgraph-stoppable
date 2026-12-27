"""What this package logs. Each line is a fixed message with its details in `extra`, so that a structured logger such as
structlog gets them as fields. No line has a text of the conversation, the arguments of a tool or a decision."""

from __future__ import annotations

import logging
from typing import TypeAlias

log = logging.getLogger("langgraph_stoppable")

Field: TypeAlias = "str | int | float | bool | list[str]"


def fields(**given: Field | None) -> dict[str, Field]:
    """Without those that aren't known. The names can't be ones that `logging` has itself, such as `name`."""
    return {key: value for key, value in given.items() if value is not None}
