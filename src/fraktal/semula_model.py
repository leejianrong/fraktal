"""A model backend that asks semula (an OpenAI-compatible mock LLM server) instead of a paid API.

(FRK-202, ADR-0016.) semula answers a call from a recording, or in record mode parks it until a
coding agent (a Haiku subagent) answers it, then records the answer. Pointed at a replay-mode
semula, a recorded scenario reruns with no agent; a prompt nobody recorded is refused (HTTP 424),
which this client reports as ``ModelUnavailable`` and the ``Mind`` turns into the rules' own
behaviour (``continue``), logged. The sim run itself never needs semula to replay: its
``decisions.jsonl`` already holds every answer.

Only the standard library is used. The key, if the server wants one, comes from ``SEMULA_API_KEY``
and is never written anywhere.

A crowd is asked in batches: one request carries up to ``batch`` observations and the answer is a
JSON list with one action each, so 25 walkers cost one call.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

SYSTEM = (
    "You steer pedestrians in a city simulation. For each observation choose the next action "
    "of that person. Reply with JSON only."
)
BATCH_HEAD = (
    "Below are {n} numbered observations. Answer with a single JSON list of exactly {n} action "
    "objects, in the same order, one per observation, each one of the actions it offers.\n"
)


class ModelUnavailable(RuntimeError):
    """The backend gave no answer (nothing recorded, unreachable, or not an answer)."""


def batch_prompt(prompts: Sequence[str]) -> str:
    """Several observations as one prompt: the single-agent template, numbered."""
    parts = [BATCH_HEAD.format(n=len(prompts))]
    parts += [f"### Observation {k}\n{p}\n" for k, p in enumerate(prompts, start=1)]
    return "\n".join(parts)


def split_answers(text: str, n: int) -> list[str]:
    """A batch answer as ``n`` single answers (JSON texts), or ``ModelUnavailable``."""
    try:
        items = json.loads(text)
    except ValueError as err:
        raise ModelUnavailable(f"batch answer is not JSON ({err})") from None
    if not isinstance(items, list) or len(items) != n:
        got = len(items) if isinstance(items, list) else type(items).__name__
        raise ModelUnavailable(f"batch answer has {got} items, expected {n}")
    return [json.dumps(item) for item in items]


class SemulaModel:
    """``mind.Model`` over semula's ``/v1/projects/<project>/chat/completions``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        project: str = "fraktal",
        timeout_s: float = 600.0,
        batch: int = 25,
    ) -> None:
        if batch < 1:
            raise ValueError("batch must be at least 1")
        self.url = f"{base_url.rstrip('/')}/v1/projects/{project}/chat/completions"
        self.timeout_s, self.batch = timeout_s, batch
        self.requests = 0  # calls made to the server: a batch is one

    def _post(self, user: str) -> str:
        body = {
            "model": "semula", "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        }  # fmt: skip
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("SEMULA_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            self.url, json.dumps(body).encode(), headers, method="POST"
        )
        self.requests += 1
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310
                payload: dict[str, Any] = json.load(response)
        except urllib.error.HTTPError as err:
            if err.code == 424:
                raise ModelUnavailable("nothing recorded for this prompt") from None
            hint = " (create the project on the server first)" if err.code == 404 else ""
            raise ModelUnavailable(f"semula answered HTTP {err.code}{hint}") from None
        except (urllib.error.URLError, TimeoutError, ValueError) as err:
            raise ModelUnavailable(f"semula unreachable or unreadable ({err})") from None
        try:
            return str(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            raise ModelUnavailable("semula's answer has no message") from None

    def decide(self, obs: dict[str, Any], prompt: str) -> str:
        return self._post(prompt)

    def decide_batch(self, items: Sequence[tuple[dict[str, Any], str]]) -> list[str | Exception]:
        """One answer (or why there is none) per item; each chunk of ``batch`` is one request."""
        out: list[str | Exception] = []
        for start in range(0, len(items), self.batch):
            chunk = items[start : start + self.batch]
            try:
                if len(chunk) == 1:
                    out.append(self._post(chunk[0][1]))
                else:
                    text = self._post(batch_prompt([p for _, p in chunk]))
                    out.extend(split_answers(text, len(chunk)))
            except ModelUnavailable as err:
                out.extend([err] * len(chunk))
        return out


__all__ = ["ModelUnavailable", "SemulaModel", "batch_prompt", "split_answers"]
