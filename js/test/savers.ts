import type { RunnableConfig } from "@langchain/core/runnables";
import { type BaseCheckpointSaver, MemorySaver } from "@langchain/langgraph";

/** Like "host=127.0.0.1 port=5432 user=postgres", as for the Python tests. A throwaway one. */
const settings = process.env.STOPPABLE_POSTGRES;
const get = (name: string) => settings?.match(new RegExp(`${name}=(\\S+)`))?.[1];

export const POSTGRES = settings && `postgresql://${get("user")}@${get("host")}:${get("port") ?? 5432}`;
export const KINDS = ["memory", "shallow", ...(POSTGRES ? ["postgres"] : [])];

/** Keeps only the latest checkpoint of each namespace, whatever is asked for. Like LangGraph's shallow Postgres in Python. */
export class Shallow extends MemorySaver {
  constructor(readonly shallow = true) {
    super();
  }

  override async put(...args: Parameters<MemorySaver["put"]>) {
    const saved = await super.put(...args);
    if (!this.shallow) return saved;
    const { thread_id: thread, checkpoint_ns: ns = "" } = args[0].configurable ?? {};
    const { id } = args[1];
    const kept = this.storage[thread]?.[ns] ?? {};
    if (!(id in kept)) return saved; // another one was saved at the same moment, and replaced it
    for (const other of Object.keys(kept)) if (other !== id) delete kept[other];
    for (const key of Object.keys(this.writes)) {
      const [itsThread, itsNs, itsId] = JSON.parse(key);
      const parent = args[0].configurable?.checkpoint_id;
      if (itsThread === thread && itsNs === ns && itsId !== id && itsId !== parent) delete this.writes[key];
    }
    return saved;
  }

  override async putWrites(...args: Parameters<MemorySaver["putWrites"]>) {
    try {
      await super.putWrites(...args);
    } catch (error) {
      // A newer checkpoint replaced this one meanwhile. A database would keep a row that nobody reads
      if (!this.shallow || !(error instanceof TypeError)) throw error;
    }
  }

  override getTuple(config: RunnableConfig) {
    if (!this.shallow) return super.getTuple(config);
    const { checkpoint_id: _, ...rest } = config.configurable ?? {};
    return super.getTuple({ ...config, configurable: rest });
  }
}

let one: { url: string; drop: () => Promise<void> } | undefined;

/** An empty one. Each test file has one, because making one takes longer than most tests. */
export async function database(): Promise<{ url: string }> {
  if (!one) {
    one = await createDatabase();
    return one;
  }
  // @ts-expect-error it comes with the checkpointer, without types
  const { default: pg } = await import("pg");
  const client = new pg.Client(one.url);
  await client.connect();
  await client.query("truncate checkpoints, checkpoint_blobs, checkpoint_writes");
  await client.end();
  return one;
}

export async function dropDatabase(): Promise<void> {
  await one?.drop();
  one = undefined;
}

async function createDatabase(): Promise<{ url: string; drop: () => Promise<void> }> {
  const { PostgresSaver } = await import("@langchain/langgraph-checkpoint-postgres");
  // @ts-expect-error it comes with the checkpointer, without types
  const { default: pg } = await import("pg");
  const name = `stoppable_js_${crypto.randomUUID().slice(0, 8)}`;
  const admin = async (statement: string) => {
    const client = new pg.Client(`${POSTGRES}/postgres`);
    await client.connect();
    await client.query(statement);
    await client.end();
  };
  await admin(`create database ${name}`);
  const url = `${POSTGRES}/${name}`;
  const saver = PostgresSaver.fromConnString(url);
  await saver.setup();
  await saver.end();
  return { url, drop: () => admin(`drop database ${name} with (force)`) };
}

export async function openSaver(kind: string): Promise<{ saver: BaseCheckpointSaver; close: () => Promise<void> }> {
  if (kind === "shallow") return { saver: new Shallow(), close: async () => {} };
  if (kind === "memory") return { saver: new MemorySaver(), close: async () => {} };
  const { PostgresSaver } = await import("@langchain/langgraph-checkpoint-postgres");
  const saver = PostgresSaver.fromConnString((await database()).url);
  return {
    saver: saver as unknown as BaseCheckpointSaver,
    close: () => saver.end(),
  };
}
