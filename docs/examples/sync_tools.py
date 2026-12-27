import time

from langchain_core.tools import tool

from langgraph_stoppable import stopped


# #region checks
@tool
def export(rows: int) -> str:
    """Export the rows."""
    for i in range(rows):
        if stopped():
            return f"Stopped after {i} of {rows} rows."
        write_row(i)  # your own code
    return f"Exported {rows} rows."


# #endregion checks


# #region waits
@tool
def wait_for_build(build: str) -> str:
    """Wait until a build is done."""
    while not is_done(build):  # your own code
        if stopped(wait=2):  # like time.sleep(2), but it wakes up at a stop
            return f"Build {build} is still running."
    return f"Build {build} is done."


# #endregion waits


def write_row(i: int) -> None:
    time.sleep(0.005)


def is_done(build: str) -> bool:
    return build == "old"
