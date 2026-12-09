"""Model backends for serving: one protocol, four implementations.

- vllm:          GPU deployments; continuous batching, by far the best throughput
- transformers:  works anywhere torch does (CPU/MPS/CUDA); simplest, slowest
- ollama:        local CPU via a merged + GGUF-quantized model (see docs/decisions.md)
- mock:          deterministic canned output for tests and frontend development
- demo:          pattern-matched SQL for hosted demos without a GPU (not the model)
"""

import re
from dataclasses import dataclass
from typing import Protocol

from sqlforge.data.prompting import build_messages, extract_sql


@dataclass
class Generation:
    sql: str
    completion_tokens: int | None = None


class ModelBackend(Protocol):
    def generate(self, schema: str, question: str) -> Generation: ...


class MockBackend:
    """Returns a fixed, parseable query; tests and `web/` dev run against this."""

    def generate(self, schema: str, question: str) -> Generation:
        first_table = "sqlite_master"
        for line in schema.splitlines():
            if "(" in line:
                name = line.split("(")[0].replace("CREATE TABLE", "").strip().strip('"')
                if name:
                    first_table = name
                    break
        return Generation(sql=f'SELECT count(*) FROM "{first_table}"', completion_tokens=7)


_TABLE_RE = re.compile(r"CREATE TABLE\s+\"?(\w+)\"?\s*\((.*)\)\s*;?\s*$", re.I)
_REF_RE = re.compile(r"(\w+)\s+\w+.*?REFERENCES\s+\"?(\w+)\"?\s*\(\s*(\w+)\s*\)", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _singular(text: str) -> str:
    return text[:-1] if text.endswith("s") and len(text) > 3 else text


class DemoBackend:
    """Pattern-matched SQL for hosted demos where no GPU is available.

    This is NOT the fine-tuned model. It answers the question shapes the web UI
    suggests (count, list a column, average, join through a foreign key, plus
    "how many <table>"), by reading the schema text. Anything else returns a
    one-row notice so the demo never shows a wrong-looking answer.
    """

    NOTICE = (
        "SELECT 'Demo mode: this host cannot run the model. "
        "Try one of the suggested questions.' AS notice"
    )

    def generate(self, schema: str, question: str) -> Generation:
        tables = self._parse(schema)
        return Generation(
            sql=self._answer(tables, question.strip().rstrip("?.! ")), completion_tokens=0
        )

    @staticmethod
    def _parse(schema: str) -> dict[str, dict]:
        tables: dict[str, dict] = {}
        for line in schema.splitlines():
            m = _TABLE_RE.match(line.strip())
            if not m:
                continue
            cols, refs = [], {}
            for part in re.split(r",\s*(?![^()]*\))", m.group(2)):
                part = part.strip()
                if not part or part.upper().startswith(("PRIMARY KEY", "FOREIGN KEY", "UNIQUE")):
                    continue
                cols.append(part.split()[0].strip('"'))
                ref = _REF_RE.match(part)
                if ref:
                    refs[ref.group(1)] = (ref.group(2), ref.group(3))
            tables[m.group(1)] = {"cols": cols, "refs": refs}
        return tables

    @staticmethod
    def _find_table(tables: dict, phrase: str) -> str | None:
        key = _norm(phrase)
        for name in tables:
            if _norm(name) in (key, _singular(key)) or _singular(_norm(name)) == _singular(key):
                return name
        return None

    @staticmethod
    def _find_col(table: dict, phrase: str) -> str | None:
        key = _norm(phrase)
        return next((c for c in table["cols"] if _norm(c) == key), None)

    def _answer(self, tables: dict, q: str) -> str:
        m = re.fullmatch(r"how many rows (?:are )?in (?:the )?(.+?) table", q, re.I)
        if m and (t := self._find_table(tables, m.group(1))):
            return f'SELECT count(*) FROM "{t}"'
        m = re.fullmatch(r"how many (.+?)(?: are there| do we have| exist| in total)?", q, re.I)
        if m and (t := self._find_table(tables, m.group(1))):
            return f'SELECT count(*) FROM "{t}"'
        m = re.fullmatch(r"list (?:every|all|each) (.+?) in (?:the )?(.+?) table", q, re.I)
        if (
            m
            and (t := self._find_table(tables, m.group(2)))
            and (c := self._find_col(tables[t], m.group(1)))
        ):
            return f'SELECT "{c}" FROM "{t}"'
        m = re.fullmatch(r"(?:list|show) (?:all|every) (?:the )?(.+)", q, re.I)
        if m and (t := self._find_table(tables, m.group(1))):
            return f'SELECT * FROM "{t}"'
        m = re.fullmatch(r"what is the (?:average|mean) (.+?) in (?:the )?(.+?) table", q, re.I)
        if (
            m
            and (t := self._find_table(tables, m.group(2)))
            and (c := self._find_col(tables[t], m.group(1)))
        ):
            return f'SELECT avg("{c}") FROM "{t}"'
        m = re.fullmatch(r"show (?:the )?(.+?) for each row of (.+)", q, re.I)
        if (
            m
            and (t := self._find_table(tables, m.group(2)))
            and (r := self._find_table(tables, m.group(1)))
        ):
            for col, (ref_table, ref_col) in tables[t]["refs"].items():
                if ref_table == r:
                    return (
                        f'SELECT "{t}".*, "{r}".* FROM "{t}" '
                        f'JOIN "{r}" ON "{t}"."{col}" = "{r}"."{ref_col}"'
                    )
        return self.NOTICE


class TransformersBackend:
    def __init__(self, model_id: str, adapter: str | None, max_new_tokens: int):
        from sqlforge.eval.generate import load_model

        self.lm = load_model(model_id, adapter_path=adapter or None)
        self.max_new_tokens = max_new_tokens

    def generate(self, schema: str, question: str) -> Generation:
        import torch

        tokenizer = self.lm.tokenizer
        prompt = tokenizer.apply_chat_template(
            build_messages(schema, question), tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(self.lm.device)
        with torch.no_grad():
            output = self.lm.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return Generation(sql=extract_sql(completion), completion_tokens=len(new_tokens))


class VLLMBackend:
    def __init__(self, model_id: str, adapter: str | None, max_new_tokens: int):
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest

        self.llm = LLM(model=model_id, enable_lora=bool(adapter), max_lora_rank=16)
        self.lora = LoRARequest("adapter", 1, adapter) if adapter else None
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)

    def generate(self, schema: str, question: str) -> Generation:
        outputs = self.llm.chat(
            [build_messages(schema, question)],
            sampling_params=self.params,
            lora_request=self.lora,
        )
        completion = outputs[0].outputs[0]
        return Generation(
            sql=extract_sql(completion.text), completion_tokens=len(completion.token_ids)
        )


class OllamaBackend:
    def __init__(self, model: str, url: str, max_new_tokens: int):
        self.model = model
        self.url = url.rstrip("/")
        self.max_new_tokens = max_new_tokens

    def generate(self, schema: str, question: str) -> Generation:
        import httpx

        response = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": build_messages(schema, question),
                "stream": False,
                "options": {"temperature": 0, "num_predict": self.max_new_tokens},
            },
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()
        return Generation(
            sql=extract_sql(data["message"]["content"]),
            completion_tokens=data.get("eval_count"),
        )


def make_backend(cfg) -> ModelBackend:
    if cfg.backend == "mock":
        return MockBackend()
    if cfg.backend == "demo":
        return DemoBackend()
    if cfg.backend == "transformers":
        return TransformersBackend(cfg.model_id, cfg.adapter, cfg.max_new_tokens)
    if cfg.backend == "vllm":
        return VLLMBackend(cfg.model_id, cfg.adapter, cfg.max_new_tokens)
    if cfg.backend == "ollama":
        return OllamaBackend(cfg.ollama_model, cfg.ollama_url, cfg.max_new_tokens)
    raise ValueError(f"unknown backend: {cfg.backend}")
