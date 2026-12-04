"""One OpenAI-compatible client for OpenAI, Groq and Ollama, with JSON validation and a spend cap."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (in, out), rounded up from list prices
PRICES = {"gpt-5-mini": (0.30, 2.50), "gpt-4.1-mini": (0.45, 1.80), "gpt-5-nano": (0.06, 0.45),
          "gpt-4.1": (2.20, 8.80), "gpt-5": (1.40, 11.00)}
DEFAULT_PRICE = (2.50, 12.00)  # unknown model


class BudgetExceeded(RuntimeError):
    pass


class Spend:
    """Tracks API spend and refuses a call whose worst case would cross LLM_BUDGET_USD."""

    def __init__(self, budget: float | None, ledger: str | None):
        self.budget, self.ledger = budget, Path(ledger) if ledger else None
        if self.ledger and not self.ledger.is_absolute():
            self.ledger = Path(__file__).resolve().parents[1] / self.ledger
        self.usd, self.calls, self.tokens_in, self.tokens_out = 0.0, 0, 0, 0
        if self.ledger and self.ledger.exists():
            d = json.loads(self.ledger.read_text())
            self.usd, self.calls = d["usd"], d["calls"]
            self.tokens_in, self.tokens_out = d["tokens_in"], d["tokens_out"]

    def check(self, est_in: int, max_out: int, price: tuple[float, float]) -> None:
        if self.budget is None:
            return
        worst = (est_in * price[0] + max_out * price[1]) / 1e6
        if self.usd + worst > self.budget:
            raise BudgetExceeded(f"Spend guard: ${self.usd:.3f} spent of ${self.budget:.2f}; the next call could "
                                 f"cost up to ${worst:.3f}, so it was not sent.")

    def add(self, tokens_in: int, tokens_out: int, price: tuple[float, float]) -> None:
        self.calls += 1
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.usd += (tokens_in * price[0] + tokens_out * price[1]) / 1e6
        if self.ledger:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            self.ledger.write_text(json.dumps({"usd": round(self.usd, 5), "calls": self.calls,
                                               "tokens_in": self.tokens_in, "tokens_out": self.tokens_out}))

PROVIDERS = {
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "default_model": "gpt-oss:20b"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "default_model": "openai/gpt-oss-20b"},
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "default_model": "gpt-4.1-mini"},
}


@dataclass
class LLMConfig:
    provider: str = "ollama"
    model: str | None = None
    temperature: float = 0.2
    max_retries: int = 2
    timeout: float = 600.0
    # includes reasoning tokens; stops runaway generations
    max_tokens: int = 8000
    reasoning_effort: str | None = "medium"

    @classmethod
    def from_env(cls) -> LLMConfig:
        return cls(provider=os.getenv("LLM_PROVIDER", "ollama"), model=os.getenv("LLM_MODEL") or None,
                   reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "medium") or None,
                   max_tokens=int(os.getenv("LLM_MAX_TOKENS", "8000")))

    @property
    def model_name(self) -> str:
        return self.model or PROVIDERS[self.provider]["default_model"]


class LLM:
    def __init__(self, cfg: LLMConfig | None = None):
        self.cfg = cfg or LLMConfig.from_env()
        if self.cfg.provider not in PROVIDERS:
            raise ValueError(f"Unknown LLM_PROVIDER {self.cfg.provider!r}; choose from {list(PROVIDERS)}")
        p = PROVIDERS[self.cfg.provider]
        key = os.getenv(p["key_env"]) if p["key_env"] else "ollama"
        if not key:
            raise RuntimeError(f"{p['key_env']} is not set (needed for LLM_PROVIDER={self.cfg.provider}).")
        self.client = OpenAI(api_key=key, base_url=p["base_url"], timeout=self.cfg.timeout)
        budget = os.getenv("LLM_BUDGET_USD")
        self.spend = Spend(float(budget) if budget else None, os.getenv("LLM_SPEND_LEDGER") or None)
        self.paid = self.cfg.provider == "openai"
        self.price = PRICES.get(self.cfg.model_name, DEFAULT_PRICE) if self.paid else (0.0, 0.0)

    @property
    def label(self) -> str:
        return f"{self.cfg.provider}:{self.cfg.model_name}"

    def json(self, system: str, user: str, schema: type[T]) -> T:
        """Get JSON matching `schema`, retrying with the validation error."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            raw = self._chat(messages, schema)
            try:
                return schema.model_validate(_extract_json(raw))
            except (ValidationError, ValueError) as e:
                last_err = e
                log.warning("LLM output invalid (attempt %d): %s", attempt + 1, str(e)[:300])
                if raw.strip():  # ask it to repair its answer
                    messages = messages[:2] + [
                        {"role": "assistant", "content": raw[:20000]},
                        {"role": "user", "content": f"That JSON was invalid:\n{str(e)[:2000]}\n"
                                                    "Return the corrected JSON object only."},
                    ]
                # empty answer: retry as is
        raise RuntimeError(f"LLM did not return valid JSON after retries: {last_err}")

    def _chat(self, messages: list[dict], schema: type[BaseModel]) -> str:
        fmt = {"type": "json_schema",
               "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
        extra = {"reasoning_effort": self.cfg.reasoning_effort} if self.cfg.reasoning_effort else {}
        # OpenAI wants max_completion_tokens
        cap = {"max_completion_tokens" if self.paid else "max_tokens": self.cfg.max_tokens}
        temp = {"temperature": self.cfg.temperature}
        for attempt in range(5):
            if self.paid:
                est_in = sum(len(m["content"]) for m in messages) // 3  # rough token estimate
                self.spend.check(est_in, self.cfg.max_tokens, self.price)
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model_name, messages=messages, response_format=fmt, **cap, **temp, **extra,
                )
                if self.paid and resp.usage:
                    self.spend.add(resp.usage.prompt_tokens, resp.usage.completion_tokens, self.price)
                choice = resp.choices[0]
                if choice.finish_reason == "length":
                    log.warning("LLM hit the %d-token output cap", self.cfg.max_tokens)
                return choice.message.content or ""
            except Exception as e:
                msg = str(e).lower()
                if "temperature" in msg and temp:
                    temp = {}  # gpt-5 rejects temperature
                    continue
                if "reasoning_effort" in msg and extra:
                    extra = {}
                    continue
                if "response_format" in msg or "json_schema" in msg:
                    fmt = {"type": "json_object"}
                    continue
                if any(s in msg for s in ("rate limit", "429", "timeout", "overloaded", "503")) and attempt < 3:
                    wait = 5 * (attempt + 1)
                    log.warning("LLM transient error, retrying in %ss: %s", wait, str(e)[:200])
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError("LLM request failed after retries")


def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)  # strip code fences
        if not m:
            raise ValueError("No JSON object found in model output") from None
        return json.loads(m.group(0))
