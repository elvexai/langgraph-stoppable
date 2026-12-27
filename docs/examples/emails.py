from collections.abc import Awaitable, Callable

from langchain_core.tools import BaseTool, tool
from langgraph.store.base import BaseStore


# #region tool
def invoice_tool(store: BaseStore, send: Callable[[str], Awaitable[None]]) -> BaseTool:
    @tool
    async def email_invoice(invoice: str) -> str:
        """Email an invoice to the customer."""
        key = f"invoice-{invoice}"  # the same each time, also if the model tries again
        earlier = await store.aget(("emails",), key)
        if earlier and earlier.value["status"] == "sent":
            return "Sent."
        if earlier:  # an earlier try didn't finish
            return "This email may already have been sent. Ask the user to check."

        await store.aput(("emails",), key, {"status": "sending"})
        await send(invoice)
        await store.aput(("emails",), key, {"status": "sent"})
        return "Sent."

    return email_invoice


# #endregion tool
