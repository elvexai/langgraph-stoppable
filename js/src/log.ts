/**
 * What this package logs. Each line is a fixed message with its details as fields. No line has a text of the
 * conversation, the arguments of a tool or a decision.
 */

/** The details of a log line, such as `threadId`, `runId` and `tool`. */
export type LogFields = Readonly<Record<string, unknown>>;

/** What `setLogger` takes. `console` is one, and so are most loggers that take the message first. */
export interface Logger {
  /** Every step, for following one run. */
  debug(message: string, fields: LogFields): void;
  /** Stops, repairs and crashes. */
  info(message: string, fields: LogFields): void;
  /** Something that you may have to look at. */
  warn(message: string, fields: LogFields): void;
}

const warningsOnly: Logger = {
  debug: () => {},
  info: () => {},
  warn: (message, fields) => console.warn(message, fields),
};

let current: Logger = warningsOnly;

/**
 * Sends everything that this package logs to your logger, instead of only the warnings to `console.warn`.
 *
 * ```ts
 * setLogger(console); // shows everything
 * ```
 *
 * It counts for the whole process, so call it once when your app starts. Your logger gets all levels, and decides
 * itself what to show.
 *
 * @param logger Your logger. With `undefined`, only warnings are shown again, through `console.warn`.
 */
export function setLogger(logger: Logger | undefined): void {
  current = logger ?? warningsOnly;
}

/** Sends one line. A logger that fails must not end a run. */
export function log(level: keyof Logger, message: string, fields: LogFields): void {
  const known = Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== undefined));
  try {
    current[level](`[langgraph-stoppable] ${message}`, known);
  } catch {}
}
