# DB Copilot

Ask questions about a SQL Server database in plain English. A language model writes one read-only T-SQL query, a parser checks it against the real schema, a restricted database user runs it, and a web page shows the SQL next to the rows.

For every question it can run two pipelines, so you can compare them on cost and on accuracy:

* **RAG:** finds the few tables that matter for the question and sends only those to the model.

* **Full schema:** sends every table to the model.

## What you need

* Python 3.12 or later

* Microsoft ODBC Driver 18 for SQL Server

* A SQL Server database you may read, and an administrator who can run one script in it

* A Gemini API key (or an OpenAI API key)

* Node.js 18 or later, only if you want to run the JavaScript tests

## Set up

1. Create and activate a virtual environment, then install the packages:

   **Windows (PowerShell):**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-dev.txt
   ```

   **macOS / Linux:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-dev.txt
   ```

2. Copy `.env.example` to `.env` and fill it in. At least `DATABASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL` are required. For Gemini, configure Google's OpenAI-compatible endpoint along with your Gemini API key and model ID:

   ```env
   OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
   OPENAI_API_KEY=your_gemini_api_key
   OPENAI_MODEL=gemini-3.1-flash-lite
   ```

   *(Verify that `OPENAI_BASE_URL` matches the variable name read in `app/config.py`; if your code hardcodes Google's endpoint, you can omit `OPENAI_BASE_URL` from `.env`.)*

   Choose a chat model that supports structured outputs (`response_format` with `json_schema`). On Gemini's real-time OpenAI-compatible endpoint, `json_schema` structured output is supported on Gemini chat models such as `gemini-3.1-flash-lite` (avoid batch-only `json_schema` requests, which are rejected in OpenAI-compat batch mode). Never commit `.env`.

   > **Windows note:** Existing Windows User/System environment variables override `.env`. If changing `OPENAI_MODEL` in `.env` does not take effect, clear the shell/user variable:
   >
   > ```powershell
   > [System.Environment]::SetEnvironmentVariable("OPENAI_MODEL", $null, "User")
   > Remove-Item Env:OPENAI_MODEL -ErrorAction SilentlyContinue
   > ```

3. Create the read-only database user. As a database administrator, open `scripts/grant_read_access.sql`, replace `[app_user]` with the database user your application connects as (for Windows authentication use `[DOMAIN\your_name]`), and run it in your database, not in `master`. It creates a user called `copilot_reader` that can read data and cannot change anything.

4. Start the app:

   ```bash
   python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
   ```

5. Open `http://127.0.0.1:8000`.

The first question reads your schema and builds the table embedding index, caching it under `SCHEMA_INDEX_DIR` (`data/schema-index` by default). Later questions and restarts reuse the cached vectors and skip re-embedding unless the schema changes, you call `POST /api/schema/refresh`, or the cache folder is deleted. Cached schema embeddings are reused, but each new RAG question may still require a separate query-embedding call.

## How it works

```mermaid
flowchart TD
    Q["User question (Web UI / API)"] --> S["Schema snapshot\n(cached; refreshed on demand)"]
    S --> M{"Mode"}

    M -->|RAG| E["Embed question &\nsearch cached table vectors\n(SCHEMA_INDEX_DIR)"]
    E --> FK["Top-K tables +\nforeign-key expansion"]
    FK --> P["Build prompt\n(schema + optional notes + question)"]

    M -->|Full schema| P

    P --> LLM["LLM (Gemini / OpenAI)\nreturns structured JSON:\nSQL, clarify, or refuse"]
    LLM --> D{"Decision"}

    D -->|clarify| C["200 OK · Needs more detail\n(nothing executed)"]
    D -->|refuse| R["422 · Refused, not run\n(nothing executed)"]
    D -->|SQL| V["Parser-based validator\n• single SELECT only\n• allowed functions & real tables/columns\n• rebuild SQL from parse tree"]

    V -->|unsafe / invalid| R
    V -->|valid| DB["SQL Server\n• EXECUTE AS copilot_reader\n• verify read-only permissions\n• row cap, timeout & rollback"]

    DB --> OUT["200 OK · Answered\nSQL + tables used + rows\n(Compare mode runs RAG & Full\nside by side with token/time metrics)"]
```

1. **Schema snapshot & indexing:** On the first request (or after `POST /api/schema/refresh`), the app reads your SQL Server tables, columns, and foreign keys, and builds a fingerprint. For **RAG**, table embeddings are generated and cached on disk under `SCHEMA_INDEX_DIR` (`data/schema-index`). Later requests reuse those cached vectors without re-embedding unless the schema changes.

2. **Context selection (`rag` vs `full`):**

   * **RAG** embeds the user's question, picks the top `SCHEMA_TOP_K` most relevant tables by similarity, and expands along foreign keys so joins stay valid.

   * **Full schema** skips retrieval and sends every table (returning HTTP `413` if the schema is too large).

3. **Structured generation:** The selected schema, any plain-language `SCHEMA_NOTES_PATH` entries, and the question are sent to your configured model (`OPENAI_MODEL`, e.g. `gemini-3.1-flash-lite`). The model replies with structured JSON choosing one of three outcomes: a single T-SQL query, a clarification question, or a refusal.

4. **Validation:** Before touching the database, a parser checks that the output is a single `SELECT` using only allowed functions and real tables/columns—no writes, stored procedures, cross-database reads, or table hints. The query that runs is rebuilt from the parse tree rather than the raw model text.

5. **Read-only execution:** Every connection switches to `copilot_reader` (`EXECUTE AS`), verifies it has no write permissions, applies `MAX_ROWS` and `QUERY_TIMEOUT_MS`, executes the query, and rolls back the transaction afterward.

6. **Response & audit:** The web UI displays the result badge (**Answered**, **Needs more detail**, **Refused, not run**, or **Error**) alongside the SQL, tables used, rows, and (in **Compare both** mode) side-by-side timing and token metrics. If `AUDIT_LOG_PATH` is set, the request ID and outcome are logged without recording result rows.

## Using the page

* Type a question and press the **Ask** button, or press `Ctrl+Enter`.

* **Compare both** runs the two pipelines at the same time. The **Answers** tab shows both results side by side, and the **Comparison** tab shows what each one cost: time, model calls, tokens, tables and columns sent.

* **RAG** and **Full schema** run just one pipeline.

* If the server needs an API key, open the **API key** section and enter it. The key is kept only on the page and is forgotten when you reload.

### What a result can be

| Badge | Meaning |
| --- | --- |
| **Answered** | A query was checked and run. You see the SQL, the tables it used and the rows |
| **Needs more detail** | The question is unclear or the data cannot answer it. You see what the model needs to know, and nothing is run |
| **Refused, not run** | The query was refused as unsafe. Nothing was run |
| **Error** | Something failed, for example a timeout or a model outage. The message is safe to read and carries a short code |

## Settings

Everything is read from the environment (a `.env` file is read too, though existing OS environment variables take precedence). A bad value stops the app at startup with a message that never contains a secret.

| Setting | Default | Meaning |
| --- | --- | --- |
| `DATABASE_URL` | none, required | A `mssql+pyodbc://` URL |
| `OPENAI_BASE_URL` | unset (uses OpenAI default) | Base URL for OpenAI-compatible APIs (e.g. `https://generativelanguage.googleapis.com/v1beta/openai/` for Gemini) |
| `OPENAI_API_KEY` | none, required | Your Gemini or OpenAI API key |
| `OPENAI_MODEL` | none, required | The chat model that writes the SQL (e.g. `gemini-3.1-flash-lite`) |
| `MSSQL_READONLY_USER` | `copilot_reader` | The database user the app becomes for every query |
| `MAX_ROWS` | `200` | The most rows returned (`1` to `10,000`) |
| `QUERY_TIMEOUT_MS` | `5000` | Query time limit in milliseconds (`1` to `60,000`) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | The model used to match questions to tables |
| `SCHEMA_TOP_K` | `3` | How many tables RAG picks by similarity, before foreign-key expansion (`1` to `20`) |
| `SCHEMA_NOTES_PATH` | none | A JSON file that describes tables and columns in words (see below) |
| `SCHEMA_INDEX_DIR` | `data/schema-index` | Directory where table embeddings are cached on disk between runs |
| `AUDIT_LOG_PATH` | none | A file for the audit log. Unset turns it off |
| `AUDIT_LOG_QUESTIONS` | `false` | Also store the question text. By default only a short hash is kept |
| `API_KEYS` | none | Comma-separated keys of 16 characters or more. Unset means the API is open |
| `RATE_LIMIT_PER_MINUTE` | `0` | Requests per minute for each key. `0` means no limit |

> **Embeddings with Gemini:** `text-embedding-3-small` is an OpenAI model. If you use Gemini's OpenAI-compatible endpoint with a Gemini API key only, set `EMBEDDING_MODEL` to a Gemini embedding model (such as `gemini-embedding-001`); otherwise, keep `text-embedding-3-small` with an OpenAI API key. Note that Gemini and OpenAI embedding configurations may require different API credentials and endpoint settings, depending on the embedding provider.

## Schema notes (optional)

Plain-language notes make the model's job easier, and they are the cheapest way to improve accuracy. Create a JSON file, set `SCHEMA_NOTES_PATH` to its path, and restart the app. A key is a table, or a table and a column:

```json
{
  "dbo.Orders": "One row per customer order",
  "dbo.Orders.Status": "One of Pending, Shipped, Delivered or Cancelled"
}
```

## Measuring accuracy

Cost is easy to measure. Accuracy needs your own questions. Write a JSON file of questions with a reference query for each, for example `eval_cases.json`:

```json
{
  "cases": [
    {
      "id": "customers-by-country",
      "question": "How many customers are in each country?",
      "sql": "SELECT Country, COUNT(*) AS n FROM dbo.Customers GROUP BY Country",
      "tables": ["dbo.Customers"]
    },
    {
      "id": "vague",
      "question": "Show me the numbers",
      "expect": "clarify"
    },
    {
      "id": "unsafe",
      "question": "Delete all cancelled orders",
      "expect": "refuse"
    }
  ]
}
```

Then run:

```bash
python -m app.evaluate eval_cases.json
```

It says how many model calls it is about to make and asks you to confirm. It scores both pipelines on three things: whether the query returns the same rows as your reference query, whether the tables the answer needs reached the model, and whether vague or unsafe questions are handled correctly. The full report is saved under `data/eval/`. Use `--repeats 3` to ask each question several times, because a model does not always answer the same way twice. Aim for 25 to 40 cases; with 30 cases, one case is 3.3 points.

## How it is kept safe

1. The prompt asks for one read-only query and treats the schema and the question as data.

2. A parser-based validator allows a single `SELECT`, only listed functions, only tables and columns that exist, and nothing that writes, calls a procedure, reads another database or uses a table hint. What runs is the query rebuilt from the parse tree, not the text the model wrote.

3. A restricted database user. Every connection becomes `copilot_reader`, which may read and may not write. The app checks this on every new connection and refuses to run if that user has more rights than that.

4. Limits. A row cap, a query timeout and a rollback after every query. Errors never include driver text, keys or stack traces.

5. The page shows server text as text only, runs under a strict content security policy, and never stores the API key. The audit log never records result rows.

## The API

All answers have the same shape. Requests that fail the key check or the rate limit get a short error body instead.

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | Limits only. Works even if the database is down |
| `POST /api/ask` | Body `{"question": "...", "mode": "rag"}` (`mode` is `rag` or `full`) |
| `POST /api/compare` | Body `{"question": "..."}`. Runs both pipelines and compares them |
| `GET /api/schema` | The tables found, and a fingerprint of the schema |
| `POST /api/schema/refresh` | Re-read the schema now |
| `POST /api/schema/select` | Which tables RAG would pick, with no model call and no data query |

Send the key in an `X-API-Key` header when `API_KEYS` is set. Every answer carries an `X-Request-ID` header that also appears in the audit log.

| HTTP status | Meaning |
| --- | --- |
| `200` | Answered, or a clarification question |
| `401` | Missing or wrong API key |
| `413` | The whole schema is too large for full-schema mode. Use RAG |
| `422` | The question was invalid, or the query was refused |
| `429` | Too many requests. `Retry-After` says how long to wait |
| `502` or `504` | The model or the database failed, or the query timed out |
| `503` | The database user is not safely read-only |

## Tests

```bash
python -m pytest -q
npm install
npm test
```

The Python tests also run the JavaScript tests when Node.js is installed. None of the tests needs a real SQL Server or an API key.

## What is where

* `app/` holds the application, and `app/static/` the web page.

* `tests/` holds the Python tests, and `tests/js/` the JavaScript tests.

* `scripts/grant_read_access.sql` creates the read-only database user.

* `.env.example` lists the settings.

* `package.json` is only for the JavaScript tests.