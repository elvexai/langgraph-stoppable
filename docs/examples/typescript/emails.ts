import type { BaseStore } from "@langchain/langgraph";
import { tool } from "langchain";
import { z } from "zod";

// #region tool
export const invoiceTool = (store: BaseStore, send: (invoice: string) => Promise<void>) =>
  tool(
    async ({ invoice }) => {
      const key = `invoice-${invoice}`; // the same each time, also if the model tries again
      const earlier = await store.get(["emails"], key);
      if (earlier?.value.status === "sent") return "Sent.";
      // An earlier try didn't finish
      if (earlier) return "This email may already have been sent. Ask the user to check.";

      await store.put(["emails"], key, { status: "sending" });
      await send(invoice);
      await store.put(["emails"], key, { status: "sent" });
      return "Sent.";
    },
    {
      name: "email_invoice",
      description: "Email an invoice to the customer.",
      schema: z.object({ invoice: z.string() }),
    },
  );
// #endregion tool
