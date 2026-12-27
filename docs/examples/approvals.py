import asyncio
from weakref import WeakValueDictionary

from langchain.agents.middleware.human_in_the_loop import Decision, HITLResponse
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from langgraph_stoppable import NotWaiting, Stop, acarry_on, aopen_interrupts, aresume


# #region tool
@tool
async def pay(amount: int) -> str:
    """Pay an invoice."""
    if interrupt({"message": f"Pay {amount}?"}) != "yes":
        return "The user said no."
    return f"Paid {amount}."


# #endregion tool


# #region checked
@tool
async def transfer(to: str, amount: int) -> str:
    """Send money."""
    payment = {"to": to, "amount": amount}
    if interrupt(payment) != {"approved": payment}:  # your UI sends back what the user saw
        return "The user didn't approve this."
    return f"Sent {amount} to {to}."


# #endregion checked


# #region terminal
async def ask_and_resume(agent: CompiledStateGraph, config: RunnableConfig, run_id: str) -> None:
    decisions = {}
    for pending in await aopen_interrupts(agent, config):
        decisions[pending.id] = input(f"{pending.value['message']} (yes or no) ")
    if not decisions:
        return  # no tool is waiting
    command = await aresume(agent, decisions, config)
    async for token, _ in agent.astream(command, config, control=Stop(run_id=run_id), stream_mode="messages"):
        print(token.text, end="")


# #endregion terminal


# #region middleware
async def ask_about_tool_calls(agent: CompiledStateGraph, config: RunnableConfig) -> dict[str, HITLResponse]:
    """The decision for each id, as `aresume` takes them."""
    decisions: dict[str, HITLResponse] = {}
    for pending in await aopen_interrupts(agent, config):
        answers: list[Decision] = []
        for action in pending.value["action_requests"]:
            answer = input(f"Run {action['name']} with {action['args']}? (yes or no) ")
            answers.append({"type": "approve"} if answer == "yes" else {"type": "reject"})
        decisions[pending.id] = {"decisions": answers}  # one for each action, in the same order
    return decisions


# #endregion middleware


# #region web
async def get_approvals(agent: CompiledStateGraph, config: RunnableConfig) -> list[dict[str, str]]:
    """First request: what should the page ask? Empty if no tool is waiting."""
    return [
        {"id": pending.id, "message": pending.value["message"]} for pending in await aopen_interrupts(agent, config)
    ]


# One lock for each thread. With more than one server, it has to be in Redis or your database
locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


async def decide(
    agent: CompiledStateGraph, config: RunnableConfig, approval_id: str, decision: str, run_id: str
) -> bool:
    """Second request: the user decided. `approval_id` is one of the ids from the first, and `run_id` a new one."""
    async with locks.setdefault(config["configurable"]["thread_id"], asyncio.Lock()):
        try:
            command = await aresume(agent, {approval_id: decision}, config)
        except NotWaiting:
            return False  # somebody has decided already, or the conversation went on
        async for _ in agent.astream(command, config, control=Stop(run_id=run_id), stream_mode="messages"):
            ...  # show it on the page, in the same way as your other runs
    return True


# #endregion web


# #region carry_on
async def after_a_crash(agent: CompiledStateGraph, config: RunnableConfig, run_id: str) -> None:
    command = await acarry_on(agent, config)  # with decisions that got lost
    state = await agent.aget_state(config)
    if command or (state.tasks and not await aopen_interrupts(agent, config)):
        async for _ in agent.astream(command, config, control=Stop(run_id=run_id), stream_mode="messages"):
            ...  # show it on the page, in the same way as your other runs


# #endregion carry_on
