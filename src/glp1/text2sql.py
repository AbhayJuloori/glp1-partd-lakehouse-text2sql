"""Text to SQL agent: question -> one Spark SQL query over the documented gold tables.

The model sees only docs/schema.md and a short instruction block, returns a
single query, and the query is run in Spark. One self-repair round is allowed:
if Spark raises, the error goes back to the model once.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request

from glp1.config import REPO_ROOT

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = os.environ.get("TEXT2SQL_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
PROMPT_VERSION = "v1"

SYSTEM = """You write Spark SQL for a Medicare Part D analytics lakehouse.
Rules:
- Use only the tables and columns in the schema below. Do not invent columns.
- Return exactly one SELECT statement and nothing else: no explanation, no code fences.
- Use the GLP-1 marts for aggregate questions; use fact_glp1 only when the question needs prescriber-level detail.
- "Spend" or "cost" means drug_cost. "Prescribers" means distinct NPIs.
- When a question asks for a share or rate, return it as a fraction (0 to 1), not a percent.
- Round nothing unless asked.

Schema:
{schema}
"""


def schema_text() -> str:
    return (REPO_ROOT / "docs" / "schema.md").read_text()


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    sql = m.group(1) if m else text
    sql = sql.strip().rstrip(";").strip()
    start = re.search(r"\b(with|select)\b", sql, re.I)
    return sql[start.start():] if start else sql


def chat(messages: list[dict], model: str = DEFAULT_MODEL, api_key: str | None = None, retries: int = 3) -> dict:
    key = api_key or os.environ["OPENROUTER_API_KEY"]
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": 4000}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(
            OPENROUTER_URL, data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        try:
            t = time.time()
            with urllib.request.urlopen(req, timeout=120) as resp:
                out = json.loads(resp.read())
            out["_latency_s"] = time.time() - t
            return out
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                time.sleep(20 * (attempt + 1))
                continue
            raise


class Text2SQL:
    def __init__(self, spark, model: str = DEFAULT_MODEL, llm=chat):
        self.spark, self.model, self.llm = spark, model, llm
        self.system = SYSTEM.format(schema=schema_text())

    def answer(self, question: str) -> dict:
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": question}]
        try:
            resp = self.llm(msgs, model=self.model)
        except Exception as e:  # provider outage or rate limit: scored as a miss, not skipped
            return {"question": question, "sql": "", "repaired": False, "rows": None,
                    "error": f"llm_unavailable: {str(e)[:200]}", "latency_s": None, "returned_model": None, "tokens": None}
        raw = resp["choices"][0]["message"]["content"] or ""
        sql = extract_sql(raw)
        rec = {"question": question, "sql": sql, "repaired": False, "error": None,
               "latency_s": resp.get("_latency_s"), "returned_model": resp.get("model"),
               "tokens": (resp.get("usage") or {}).get("total_tokens")}
        try:
            rec["rows"] = [tuple(r) for r in self.spark.sql(sql).collect()]
        except Exception as e:  # one repair round with the Spark error
            err = str(e).split("\n")[0][:500]
            msgs += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Spark raised: {err}\nReturn a corrected query only."}]
            try:
                t0 = time.time()
                resp = self.llm(msgs, model=self.model)
                # latency and tokens cover both calls, so a repaired answer is not reported as cheaper
                rec["latency_s"] = (rec["latency_s"] or 0) + (resp.get("_latency_s") or time.time() - t0)
                if rec["tokens"] is not None:
                    rec["tokens"] += (resp.get("usage") or {}).get("total_tokens") or 0
                sql = extract_sql(resp["choices"][0]["message"]["content"] or "")
                rec.update(sql=sql, repaired=True)
                rec["rows"] = [tuple(r) for r in self.spark.sql(sql).collect()]
            except Exception as e2:
                rec["error"] = str(e2).split("\n")[0][:500]
                rec["rows"] = None
        return rec
