"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { SchemaBrowser } from "@/components/schema-browser";
import { ThemeToggle } from "@/components/theme-toggle";
import { apiErrorMessage } from "@/lib/api-error";
import { downloadCsv } from "@/lib/csv";
import { loadDraft, saveDraft } from "@/lib/draft";
import { exampleQuestions } from "@/lib/examples";
import { highlightSql } from "@/lib/highlight";
import { addToHistory, loadHistory, saveHistory, type HistoryEntry } from "@/lib/history";
import { initialDatabase, loadDatabase, saveDatabase } from "@/lib/prefs";
import { parseSchema } from "@/lib/schema";

const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
// Fallback until /health reports the server's max_question_chars (configs/serve.yaml).
// The API enforces the cap; the UI only warns early.
const DEFAULT_MAX_QUESTION_CHARS = 500;

interface QueryResult {
  sql: string;
  latency_ms: number;
  tokens_per_second: number | null;
  columns: string[];
  rows: unknown[][];
  truncated: boolean;
  execution_error: string | null;
}

// The database and question a result came from: the picker and the text box may have moved on since.
type ShownResult = QueryResult & { dbId: string; question: string };

type ApiStatus = { state: "checking" } | { state: "online"; backend: string } | { state: "offline" };

function StatusPill({ status }: { status: ApiStatus }) {
  const label =
    status.state === "online"
      ? status.backend === "demo" || status.backend === "mock"
        ? "API online · demo mode"
        : `API online · ${status.backend} backend`
      : status.state === "offline"
        ? "API unreachable"
        : "Connecting…";
  return (
    <span className={`status-pill ${status.state}`} title={API}>
      <span className="dot" aria-hidden />
      {label}
    </span>
  );
}

// Past this many characters a cell is likely clipped by the CSS width cap,
// so the full value goes in a tooltip.
const LONG_CELL = 40;

function Cell({ value }: { value: unknown }) {
  if (value === null) return <td className="null">NULL</td>;
  if (typeof value === "number") return <td className="num">{value}</td>;
  const text = String(value);
  return (
    <td title={text.length > LONG_CELL ? text : undefined}>
      <span className="cell-text">{text}</span>
    </td>
  );
}

export default function Home() {
  const [status, setStatus] = useState<ApiStatus>({ state: "checking" });
  const [databases, setDatabases] = useState<string[]>([]);
  const [dbHint, setDbHint] = useState("");
  const [dbLoadFailed, setDbLoadFailed] = useState(false);
  const [dbId, setDbId] = useState("");
  const [schema, setSchema] = useState("");
  const [schemaError, setSchemaError] = useState("");
  const [schemaAttempt, setSchemaAttempt] = useState(0);
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<ShownResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [copyFailed, setCopyFailed] = useState(false);
  const [cancelled, setCancelled] = useState(false);
  const [shortcut, setShortcut] = useState("Ctrl ↵");
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  // The mock backend returns a canned query, so its tok/s figure says nothing about a real model.
  const showThroughput = !(status.state === "online" && (status.backend === "mock" || status.backend === "demo"));
  const [maxQuestionChars, setMaxQuestionChars] = useState(DEFAULT_MAX_QUESTION_CHARS);

  const loadDatabases = useCallback(() => {
    setError("");
    fetch(`${API}/databases`)
      .then(async (r) => {
        if (!r.ok) {
          const body = await r.json().catch(() => null);
          throw new Error(apiErrorMessage(body, r.status));
        }
        return r.json();
      })
      .then((d) => {
        setDatabases(d.databases);
        setDbHint(d.hint ?? "");
        setDbLoadFailed(false);
        if (d.databases.length) {
          setDbId((current) => current || initialDatabase(d.databases, loadDatabase()));
        }
      })
      .catch((e) => {
        setDbLoadFailed(true);
        setError(
          e instanceof TypeError ? `Could not reach the API at ${API}` : `Could not load databases: ${e.message}`,
        );
      });
  }, []);

  const loadHealth = useCallback(() => {
    fetch(`${API}/health`)
      .then((r) => {
        if (!r.ok) throw new Error(`API error ${r.status}`);
        return r.json();
      })
      .then((d) => {
        setStatus({ state: "online", backend: d.backend });
        if (Number.isInteger(d.max_question_chars) && d.max_question_chars > 0) {
          setMaxQuestionChars(d.max_question_chars);
        }
      })
      .catch(() => setStatus({ state: "offline" }));
  }, []);

  useEffect(() => {
    if (/Mac|iPhone|iPad/.test(navigator.userAgent)) setShortcut("⌘ ↵");
    setHistory(loadHistory());
    setQuestion(loadDraft());
    loadDatabases();
    loadHealth();
  }, [loadDatabases, loadHealth]);

  useEffect(() => {
    if (!dbId) return;
    setSchema("");
    setSchemaError("");
    // Ignore a slow response for a database the picker has already moved off.
    let stale = false;
    fetch(`${API}/schema/${dbId}`)
      .then(async (r) => {
        if (!r.ok) {
          const body = await r.json().catch(() => null);
          throw new Error(apiErrorMessage(body, r.status));
        }
        return r.json();
      })
      .then((d) => {
        if (!stale) setSchema(d.schema);
      })
      .catch((e) => {
        if (!stale) setSchemaError(e instanceof Error ? e.message : String(e));
      });
    return () => {
      stale = true;
    };
  }, [dbId, schemaAttempt]);

  const questionRef = useRef<HTMLTextAreaElement>(null);
  const resultRef = useRef<HTMLElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  // On a phone the result lands below the fold (question, examples and recent list come first).
  // "nearest" is a no-op when it is already visible, so wide layouts do not jump.
  useEffect(() => {
    if (!result) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    resultRef.current?.scrollIntoView({ block: "nearest", behavior: reduce ? "auto" : "smooth" });
  }, [result]);
  const announcement = loading
    ? "Generating SQL…"
    : cancelled
      ? "Request cancelled."
      : copied
      ? "SQL copied to clipboard."
      : copyFailed
        ? "Could not copy. Select the SQL and copy it by hand."
        : result
        ? result.execution_error
          ? "SQL generated, but running it failed."
          : `SQL generated. The query returned ${result.rows.length} ${result.rows.length === 1 ? "row" : "rows"}.`
        : "";
  const examples = useMemo(() => exampleQuestions(parseSchema(schema)), [schema]);

  // Code points, like Python's len() on the server (emoji count once, not twice).
  const questionLength = [...question.trim()].length;
  const tooLong = questionLength > maxQuestionChars;

  const ask = useCallback(async () => {
    if (!question.trim() || tooLong || !dbId || loading) return;
    setLoading(true);
    setError("");
    setResult(null);
    setCopied(false);
    setCopyFailed(false);
    setCancelled(false);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const response = await fetch(`${API}/query`, {
        method: "POST",
        signal: controller.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question.trim(), db_id: dbId }),
      });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        const wait = Number(response.headers.get("Retry-After"));
        if (response.status === 429 && wait > 0) {
          throw new Error(`Too many requests. Try again in ${wait} ${wait === 1 ? "second" : "seconds"}.`);
        }
        throw new Error(apiErrorMessage(body, response.status));
      }
      setResult({ ...((await response.json()) as QueryResult), dbId, question: question.trim() });
      setHistory((h) => addToHistory(h, { dbId, question: question.trim() }));
    } catch (e) {
      // A user-initiated cancel is not an error worth a red banner.
      if (e instanceof DOMException && e.name === "AbortError") setCancelled(true);
      else setError(e instanceof Error ? e.message : String(e));
    } finally {
      abortRef.current = null;
      setLoading(false);
    }
  }, [question, tooLong, dbId, loading]);

  const copySql = useCallback(async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.sql);
      setCopyFailed(false);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard needs a secure context; say so, the SQL stays selectable by hand.
      setCopyFailed(true);
      setTimeout(() => setCopyFailed(false), 3000);
    }
  }, [result]);

  return (
    <div className="container">
      <header className="site-header">
        <div className="brand">
          <span className="logo" aria-hidden>
            <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="2">
              <ellipse cx="12" cy="5.5" rx="7.5" ry="3" />
              <path d="M4.5 5.5v6c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-6" />
              <path d="M4.5 11.5v6c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-6" />
            </svg>
          </span>
          <div>
            <h1>SQLForge</h1>
            <p>Ask in English — a fine-tuned 1.5B model writes the SQL, a read-only sandbox runs it.</p>
          </div>
        </div>
        <div className="header-actions">
          <StatusPill status={status} />
          <ThemeToggle />
        </div>
      </header>

      {status.state === "online" && (status.backend === "demo" || status.backend === "mock") && (
        <div className="demo-banner" role="note">
          <strong>Demo mode.</strong> This free host can&apos;t run the fine-tuned 1.5B model, so a small
          rule-based translator answers the suggested questions below against real sample databases. The
          model, training code and eval results are in the{" "}
          <a href="https://github.com/Adityakumarjha087/SqlForgeLLM" target="_blank" rel="noreferrer">
            GitHub repo
          </a>
          .
        </div>
      )}

      <div className="layout">
        <aside className="panel sidebar">
          <label className="panel-title" htmlFor="db-select">
            Database
          </label>
          <select
            id="db-select"
            value={dbId}
            disabled={databases.length === 0}
            onChange={(e) => {
              setDbId(e.target.value);
              saveDatabase(e.target.value);
            }}
          >
            {databases.length === 0 && (
              <option value="">{status.state === "offline" ? "API unreachable" : "Loading databases…"}</option>
            )}
            {databases.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
          {dbHint && <p className="hint">{dbHint}</p>}
          <h2 className="panel-title spaced">Schema</h2>
          {dbId && schemaError ? (
            <p className="error" role="alert">
              Could not load the schema: {schemaError}{" "}
              <button type="button" className="link-button" onClick={() => setSchemaAttempt((n) => n + 1)}>
                Retry
              </button>
            </p>
          ) : (
            dbId && <SchemaBrowser schema={schema} />
          )}
        </aside>

        <main className="workspace" aria-busy={loading}>
          {/* Screen readers hear progress and outcome without moving focus. */}
          <p className="sr-only" role="status" aria-live="polite">
            {announcement}
          </p>
          <section className="panel">
            <label className="panel-title" htmlFor="question">
              Question
            </label>
            <textarea
              ref={questionRef}
              id="question"
              value={question}
              placeholder="e.g. How many singers are there, by country?"
              aria-invalid={tooLong}
              aria-describedby="question-count"
              onChange={(e) => {
                setQuestion(e.target.value);
                saveDraft(e.target.value);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) ask();
                else if (e.key === "Escape") abortRef.current?.abort();
              }}
            />
            {examples.length > 0 && (
              <div className="examples">
                <span className="examples-label">Try</span>
                {examples.map((example) => (
                  <button
                    key={example}
                    type="button"
                    className="example-chip"
                    onClick={() => {
                      setQuestion(example);
                      saveDraft(example);
                      questionRef.current?.focus();
                    }}
                  >
                    {example}
                  </button>
                ))}
              </div>
            )}
            <div className="ask-row">
              <span className="hint kbd-hint">
                <kbd>{shortcut}</kbd> to run{loading && (
                  <>
                    {" · "}
                    <kbd>Esc</kbd> to cancel
                  </>
                )}
              </span>
              <span
                id="question-count"
                className={`char-count${tooLong ? " over" : questionLength > maxQuestionChars * 0.9 ? " near" : ""}`}
              >
                {questionLength}/{maxQuestionChars}
                {tooLong && " · too long"}
              </span>
              {question && (
                <button
                  type="button"
                  className="link-button clear-question"
                  onClick={() => {
                    setQuestion("");
                    saveDraft("");
                    questionRef.current?.focus();
                  }}
                >
                  Clear
                </button>
              )}
              {loading && (
                <button type="button" className="btn-ghost cancel-ask" onClick={() => abortRef.current?.abort()}>
                  Cancel
                </button>
              )}
              <button
                className="btn-primary"
                onClick={ask}
                disabled={loading || !question.trim() || tooLong || !dbId}
              >
                {loading ? "Generating…" : "Generate & run"}
              </button>
            </div>
            {error && (
              <p className="error" role="alert">
                {error}
                {dbLoadFailed && (
                  <>
                    {" "}
                    <button
                      type="button"
                      className="link-button"
                      onClick={() => {
                        loadDatabases();
                        loadHealth();
                      }}
                    >
                      Retry
                    </button>
                  </>
                )}
              </p>
            )}
            {history.length > 0 && (
              <div className="history">
                <div className="history-head">
                  <span className="examples-label">Recent</span>
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => {
                      setHistory([]);
                      saveHistory([]);
                    }}
                  >
                    Clear
                  </button>
                </div>
                <ul>
                  {history.map((entry) => (
                    <li key={`${entry.dbId}\u0000${entry.question}`}>
                      <button
                        type="button"
                        title={`Restore this question on ${entry.dbId}`}
                        onClick={() => {
                          if (databases.includes(entry.dbId)) {
                            setDbId(entry.dbId);
                            saveDatabase(entry.dbId);
                          }
                          setQuestion(entry.question);
                          saveDraft(entry.question);
                          questionRef.current?.focus();
                        }}
                      >
                        <span className="history-db">{entry.dbId}</span>
                        <span className="history-question">{entry.question}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          {loading && (
            <section className="panel" aria-busy="true" aria-label="Generating SQL">
              <div className="panel-head">
                <h2 className="panel-title">Generated SQL</h2>
              </div>
              <div className="skeleton" aria-hidden />
              <div className="skeleton short" aria-hidden />
            </section>
          )}

          {!loading && !result && !error && (
            <section className="panel empty-state">
              <p>
                {cancelled
                  ? "Request cancelled. Edit the question and run it again when you are ready."
                  : "Pick a database, browse its tables, and ask a question. The generated query and its rows show up here."}
              </p>
            </section>
          )}

          {result && (
            <>
              <section className="panel" ref={resultRef}>
                <div className="panel-head">
                  <h2 className="panel-title">Generated SQL</h2>
                  <div className="chips">
                    <span className="chip" title="Database this query was written for">
                      {result.dbId}
                    </span>
                    <span className="chip">{result.latency_ms.toFixed(0)} ms</span>
                    {showThroughput && result.tokens_per_second ? (
                      <span className="chip">{result.tokens_per_second.toFixed(1)} tok/s</span>
                    ) : null}
                    <button
                      type="button"
                      className="btn-ghost"
                      aria-label={copied ? "Copied" : copyFailed ? "Copy failed" : "Copy SQL"}
                      onClick={copySql}
                    >
                      {copied ? "Copied" : copyFailed ? "Copy failed" : "Copy"}
                    </button>
                  </div>
                </div>
                <p className="asked">
                  <span className="asked-label">Asked</span> {result.question}
                </p>
                <pre className="sql-block">{highlightSql(result.sql)}</pre>
              </section>

              <section className="panel">
                <div className="panel-head">
                  <h2 className="panel-title">Result</h2>
                  {!result.execution_error && (
                    <div className="chips">
                      <span className="chip">
                        {result.rows.length} {result.rows.length === 1 ? "row" : "rows"}
                      </span>
                      {result.truncated && <span className="chip warn">truncated</span>}
                      {result.rows.length > 0 && (
                        <button
                          type="button"
                          className="btn-ghost"
                          title="Download these rows as CSV"
                          aria-label="Download result as CSV"
                          onClick={() =>
                            downloadCsv(`${result.dbId}-result.csv`, result.columns, result.rows)
                          }
                        >
                          CSV
                        </button>
                      )}
                    </div>
                  )}
                </div>
                {result.execution_error ? (
                  <p className="error exec-error">
                    <strong>The generated SQL failed to run.</strong>
                    <code>{result.execution_error}</code>
                  </p>
                ) : result.rows.length === 0 ? (
                  <p className="hint">Query ran fine but returned no rows.</p>
                ) : (
                  <div className="table-wrap" tabIndex={0} role="region" aria-label="Query result rows (scrollable)">
                    <table>
                      <caption className="sr-only">
                        Query result: {result.rows.length} {result.rows.length === 1 ? "row" : "rows"},{" "}
                        {result.columns.length} {result.columns.length === 1 ? "column" : "columns"}
                      </caption>
                      <thead>
                        <tr>
                          {result.columns.map((c, i) => (
                            <th key={i} scope="col">
                              {c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {result.rows.map((row, i) => (
                          <tr key={i}>
                            {row.map((cell, j) => (
                              <Cell key={j} value={cell} />
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                {result.truncated && (
                  <p className="hint">Showing the first {result.rows.length} rows (server row limit).</p>
                )}
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
