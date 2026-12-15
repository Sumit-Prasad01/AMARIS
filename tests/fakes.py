"""Deterministic in-memory fakes for LLMs, embeddings, cross-encoders, and Redis."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


@dataclass
class FakeAIMessage:
    content: str
    usage_metadata: Optional[Dict[str, int]] = None


class FakeLLM:
    """Deterministic fake chat model returning canned JSON/text matched to prompt type."""

    def __init__(self, handler: Optional[Callable[[str], str]] = None) -> None:
        self.calls: List[str] = []
        self._handler = handler

    def invoke(self, prompt: Any) -> FakeAIMessage:
        text = prompt if isinstance(prompt, str) else str(prompt)
        self.calls.append(text)
        out = self._handler(text) if self._handler is not None else self._default_response(text)
        in_tok = max(1, len(text.split()))
        out_tok = max(1, len(out.split()))
        return FakeAIMessage(
            content=out,
            usage_metadata={
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            },
        )

    async def astream(self, prompt: Any):
        msg = self.invoke(prompt)
        for chunk in msg.content.split(" "):
            yield FakeAIMessage(content=chunk + " ")

    def _default_response(self, prompt: str) -> str:
        lower = prompt.lower()
        if "scientific paper entity extractor" in lower:
            return json.dumps(
                {
                    "models": ["SparseSciBERT"],
                    "datasets": ["SciFact", "PubMedQA"],
                    "metrics": ["F1", "accuracy"],
                    "methods": ["sliding window attention", "contrastive InfoNCE"],
                    "tasks": ["scientific claim verification"],
                    "hyperparameters": {"window": 256},
                    "authors": ["Test Author"],
                    "year": "2024",
                }
            )
        if "scientific knowledge graph construction engine" in lower:
            return json.dumps(
                [
                    {
                        "subject": "SparseSciBERT",
                        "relation": "EVALUATED_ON",
                        "object": "SciFact",
                        "confidence": 1.0,
                    },
                    {
                        "subject": "SparseSciBERT",
                        "relation": "ACHIEVES",
                        "object": "74.2 F1 on SciFact",
                        "confidence": 1.0,
                    },
                ]
            )
        if "scientific paper review critic" in lower:
            return json.dumps(
                {
                    "quality_score": 8.5,
                    "is_complete": True,
                    "missing_entities": [],
                    "inconsistencies": [],
                    "feedback": "Summary covers model, datasets, and metrics cleanly.",
                }
            )
        if "research gap analyst specializing in cross-paper" in lower:
            return json.dumps(
                {
                    "cross_paper_gaps": [
                        {
                            "gap": "SparseSciBERT has not been evaluated on OGBN-Arxiv.",
                            "novelty_score": 8.0,
                            "paper_1": "sample_paper.pdf",
                            "paper_2": "sample_paper_2.pdf",
                            "supporting_evidence": "Paper 1 evaluates SciFact while Paper 2 evaluates OGBN-Arxiv.",
                            "suggested_experiment": "Evaluate SparseSciBERT on OGBN-Arxiv using accuracy.",
                        }
                    ],
                    "field_level_insight": "Benchmarks remain fragmented across text and graph corpora.",
                    "overall_novelty_score": 8.0,
                }
            )
        if "research gap analyst" in lower:
            return json.dumps(
                {
                    "research_gaps": [
                        {
                            "gap": "SparseSciBERT is not evaluated on multilingual corpora.",
                            "novelty_score": 8.0,
                            "supporting_evidence": "The paper states evaluation covers English papers only.",
                            "suggested_experiment": "Evaluate SparseSciBERT on multilingual SciFact using F1.",
                        }
                    ],
                    "future_directions": [
                        "Extend SparseSciBERT to multilingual corpora.",
                        "Evaluate SparseSciBERT on citation graphs.",
                        "Benchmark SparseSciBERT on longer 8k-token documents.",
                        "Compare SparseSciBERT against SciBERT with dense retrieval.",
                    ],
                    "overall_novelty_score": 8.0,
                }
            )
        if "identify the main research themes" in lower:
            return json.dumps(
                {
                    "themes": [
                        "Theme 1: Sparse attention for long scientific documents",
                        "Theme 2: Dense passage retrieval and claim verification",
                        "Theme 3: Memory-efficient transformer inference",
                        "Theme 4: Cross-benchmark evaluation on SciFact and PubMedQA",
                    ]
                }
            )
        if "structured literature review" in lower:
            para = (
                "SparseSciBERT addresses long-document scientific retrieval on SciFact and PubMedQA. "
                "Sliding window attention of width 256 reduces peak GPU memory while preserving context. "
                "Experiments show 74.2 F1 on SciFact compared to 69.8 F1 for SciBERT and 61.5 F1 for BM25."
            )
            return json.dumps(
                {
                    "review_text": f"{para} [PARA] {para} [PARA] {para} [PARA] {para}",
                    "research_gaps_summary": (
                        "Current evaluation is limited to English corpora. "
                        "Multilingual benchmarks remain untested. "
                        "Citation-graph reasoning requires further study."
                    ),
                    "future_directions": (
                        "Evaluate on multilingual corpora. "
                        "Integrate citation graph edges. "
                        "Test longer context windows. "
                        "Compare with sparse-dense hybrids."
                    ),
                    "overall_quality": 8.2,
                }
            )
        if "comparison_table" in lower or "structured comparison" in lower:
            return json.dumps(
                {
                    "comparison_table": {
                        "headers": ["Paper", "Model", "Dataset", "Key Metric", "Score", "Year"],
                        "rows": [
                            ["sample_paper.pdf", "SparseSciBERT", "SciFact", "F1", "74.2", "2024"]
                        ],
                    },
                    "ranking": "Ranked by F1: 1. SparseSciBERT",
                    "evolution_trends": "Sparse attention extends SciBERT to longer documents.",
                    "positioning": "SparseSciBERT improves accuracy over SciBERT and BM25.",
                    "web_papers_used": [],
                }
            )
        return (
            "SparseSciBERT evaluates on SciFact (74.2 F1) and PubMedQA (71.4 accuracy) "
            "using sliding window attention."
        )


class FakeEmbeddings:
    """Deterministic hash-based 384-dimensional unit-normalized embeddings."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec: List[float] = []
        seed = text.encode("utf-8")
        counter = 0
        while len(vec) < self.dim:
            digest = hashlib.sha256(seed + counter.to_bytes(4, "little")).digest()
            for i in range(0, len(digest), 4):
                if len(vec) >= self.dim:
                    break
                val = int.from_bytes(digest[i : i + 4], "little", signed=True)
                vec.append(val / 2147483648.0)
            counter += 1
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class _ScoreArray(list):
    """Minimal list subclass providing .argmax() like numpy.ndarray."""

    def argmax(self) -> int:
        if not self:
            return 0
        return max(range(len(self)), key=lambda i: self[i])


class FakeCrossEncoder:
    """Deterministic token-overlap cross-encoder returning predictable scores."""

    def __init__(self, fixed_score: Optional[float] = None) -> None:
        self.fixed_score = fixed_score
        self.calls: List[List[Tuple[str, str]]] = []

    def predict(self, pairs: Iterable[Tuple[str, str]]) -> _ScoreArray:
        pair_list = list(pairs)
        self.calls.append(pair_list)
        if self.fixed_score is not None:
            return _ScoreArray([self.fixed_score for _ in pair_list])

        scores = []
        for q, doc in pair_list:
            q_tokens = set(q.lower().split())
            d_tokens = set(doc.lower().split())
            overlap = len(q_tokens & d_tokens)
            scores.append(1.5 if overlap > 0 else -4.0)
        return _ScoreArray(scores)


class FakeRedis:
    """Minimal async Redis double for unit tests (hash/list/string/pipeline)."""

    def __init__(self) -> None:
        self.kv: Dict[str, str] = {}
        self.lists: Dict[str, List[str]] = {}
        self.zsets: Dict[str, Dict[str, float]] = {}
        self.ttls: Dict[str, int] = {}

    async def ping(self) -> bool:
        return True

    async def set(self, key: str, value: str, ex: Optional[int] = None) -> None:
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.kv[key] = value
        self.ttls[key] = ttl

    async def get(self, key: str) -> Optional[str]:
        return self.kv.get(key)

    async def getdel(self, key: str) -> Optional[str]:
        val = self.kv.pop(key, None)
        self.ttls.pop(key, None)
        return val

    async def incr(self, key: str) -> int:
        val = int(self.kv.get(key, "0")) + 1
        self.kv[key] = str(val)
        return val

    async def expire(self, key: str, ttl: int) -> bool:
        if key in self.kv or key in self.lists or key in self.zsets:
            self.ttls[key] = ttl
            return True
        return False

    async def ttl(self, key: str) -> int:
        return self.ttls.get(key, -1)

    async def exists(self, key: str) -> int:
        return 1 if key in self.kv or key in self.lists or key in self.zsets else 0

    async def delete(self, key: str) -> None:
        self.kv.pop(key, None)
        self.lists.pop(key, None)
        self.zsets.pop(key, None)
        self.ttls.pop(key, None)

    async def rpush(self, key: str, *values: str) -> int:
        lst = self.lists.setdefault(key, [])
        lst.extend(values)
        return len(lst)

    async def lpop(self, key: str) -> Optional[str]:
        lst = self.lists.get(key, [])
        return lst.pop(0) if lst else None

    async def blmove(
        self,
        first_list: str,
        second_list: str,
        timeout: float = 0,
        src: str = "LEFT",
        dest: str = "RIGHT",
    ) -> Optional[str]:
        lst = self.lists.get(first_list, [])
        if not lst:
            return None
        item = lst.pop(0) if src.upper() == "LEFT" else lst.pop(-1)
        dst = self.lists.setdefault(second_list, [])
        if dest.upper() == "LEFT":
            dst.insert(0, item)
        else:
            dst.append(item)
        return item

    async def lrem(self, key: str, _count: int, value: str) -> int:
        lst = self.lists.get(key, [])
        if value in lst:
            lst.remove(value)
            return 1
        return 0

    async def zadd(self, key: str, mapping: Dict[str, float]) -> int:
        zs = self.zsets.setdefault(key, {})
        added = 0
        for member, score in mapping.items():
            if member not in zs:
                added += 1
            zs[member] = float(score)
        return added

    async def zremrangebyscore(self, key: str, min_score: float, max_score: float) -> int:
        zs = self.zsets.get(key, {})
        drop = [m for m, s in zs.items() if min_score <= s <= max_score]
        for m in drop:
            del zs[m]
        return len(drop)

    async def zrange(
        self, key: str, start: int, end: int, withscores: bool = False
    ) -> List[Any]:
        zs = self.zsets.get(key, {})
        ordered = sorted(zs.items(), key=lambda kv: kv[1])
        slice_end = None if end == -1 else end + 1
        sliced = ordered[start:slice_end]
        return sliced if withscores else [m for m, _ in sliced]

    async def zrangebyscore(
        self, key: str, min_score: float, max_score: float, withscores: bool = False
    ) -> List[Any]:
        zs = self.zsets.get(key, {})
        ordered = sorted(
            ((m, s) for m, s in zs.items() if min_score <= s <= max_score),
            key=lambda kv: kv[1],
        )
        return ordered if withscores else [m for m, _ in ordered]

    async def lrange(self, key: str, start: int, end: int) -> List[str]:
        items = self.lists.get(key, [])
        if end == -1:
            return items[start:]
        return items[start : end + 1]

    def pipeline(self, transaction: bool = True) -> "FakeRedisPipeline":
        return FakeRedisPipeline(self)


class FakeRedisPipeline:
    def __init__(self, store: FakeRedis) -> None:
        self._store = store

    async def __aenter__(self) -> "FakeRedisPipeline":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def rpush(self, key: str, value: str) -> None:
        self._store.lists.setdefault(key, []).append(value)

    async def ltrim(self, key: str, start: int, end: int) -> None:
        items = self._store.lists.get(key, [])
        if start < 0 and end == -1:
            self._store.lists[key] = items[start:]

    async def expire(self, key: str, ttl: int) -> None:
        self._store.ttls[key] = ttl

    async def execute(self) -> List[bool]:
        return [True]
