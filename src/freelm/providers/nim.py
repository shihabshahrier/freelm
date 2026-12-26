"""NVIDIA NIM (https://build.nvidia.com) — OpenAI-compatible.

Base: https://integrate.api.nvidia.com/v1
Auth: Authorization: Bearer nvapi-...

Free access comes with an NVIDIA developer account, for prototyping and
testing; there is no fixed public rpd, so ``rpd`` defaults to None and we just
pace rpm.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..registry import ModelSpec
from .base import Provider


class NIM(Provider):
    name = "nim"
    base_url = "https://integrate.api.nvidia.com/v1"

    TIERS: Dict[str, Dict[str, Any]] = {
        "free": {"rpm": 40, "rpd": None},
    }

    # Checked live 2026-12-07: every id below answered a chat and a tool call on
    # a free key. NVIDIA retires ids often (four of the six listed in October
    # reached end of life by 2026-11-18, HTTP 410); a retired one is benched at
    # runtime. /models also lists embedders, classifiers and ids that 404 for a
    # free account, so discovery stays off and this list is curated. The two
    # plain models lead; the others think first, so they need room in max_tokens.
    DEFAULT_MODELS = [
        ModelSpec("nvidia/nemotron-3.5-bolt-e4b", ("chat", "small", "fast", "tools")),
        ModelSpec("poolside/laguna-xs-2.1", ("chat", "small", "fast", "tools")),
        ModelSpec("nvidia/nemotron-3.5-super-vl-120b-a12b", ("chat", "large", "tools", "vision", "reasoning")),
        ModelSpec("nvidia/nemotron-3.5-lightning-30b-a3b", ("chat", "fast", "tools", "reasoning")),
        ModelSpec("nvidia/nemotron-3-ultra-550b-a55b", ("chat", "large", "tools", "reasoning")),
        ModelSpec("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning", ("chat", "small", "fast", "tools", "reasoning")),
        ModelSpec("minimaxai/minimax-m3.1-flash", ("chat", "fast", "tools", "reasoning")),
        ModelSpec("thinkingmachines/inkling-2-small", ("chat", "small", "fast", "tools", "reasoning")),
    ]

    def reasoning_off(self, model_id: str) -> List[Dict[str, Any]]:
        # "none" stopped the thinking of the three nemotron thinkers that
        # answered on 2026-12-27. The other models were not answering that day,
        # so nothing is known about them and they are left alone.
        spec = next((m for m in self.models if m.id == model_id), None)
        if "nemotron" in model_id and spec is not None and "reasoning" in spec.tags:
            return [{"reasoning_effort": "none"}]
        return []
