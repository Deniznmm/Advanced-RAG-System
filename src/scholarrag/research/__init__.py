"""Research assistant: paper search, structured insight extraction and method comparison."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from scholarrag.generation.prompts import COMPARE_SYSTEM, EXTRACT_SYSTEM
from scholarrag.text import split_sentences

if TYPE_CHECKING:  # pragma: no cover
    from scholarrag.pipeline import ScholarRAG
    from scholarrag.schema import Document

KNOWN_DATASETS = [
    "Natural Questions", "TriviaQA", "HotpotQA", "SQuAD", "MS MARCO", "BEIR", "MTEB", "WebQuestions",
    "CuratedTREC", "FEVER", "KILT", "PopQA", "ASQA", "2WikiMultiHopQA", "MuSiQue", "TREC-COVID", "TREC DL",
    "NFCorpus", "SciFact", "SciDocs", "FiQA", "ArguAna", "Touche", "Quora", "DBPedia", "CQADupStack",
    "ImageNet", "COCO", "GLUE", "SuperGLUE", "WMT", "Wikipedia", "Common Crawl", "C4", "The Pile",
    "LoTTE", "MIRACL", "Mr. TyDi", "BioASQ", "PubMedQA", "ELI5", "WoW", "Wizard of Wikipedia",
    "RGB", "MultiHop-RAG", "LongBench", "NarrativeQA", "QASPER", "StrategyQA", "GSM8K", "MMLU",
    "TruthfulQA", "Biography", "ARC-Challenge", "PubHealth", "BookCorpus", "LLM-AggreFact", "RAGTruth",
    "EntityQuestions", "QuALITY", "QMSum", "WikiEval", "NovelEval", "TREC CAR", "TREC-CAR", "LETOR", "MKQA",
    "MLDR", "IIRC", "WikiAsp", "MultiFieldQA", "NaturalQuestions-Open", "FactoidWiki", "CCPairs", "Climate-FEVER",
]
KNOWN_METRICS = [
    "nDCG@10", "nDCG", "MRR@10", "MRR", "Recall@100", "Recall@20", "Recall@5", "Recall@k", "Recall",
    "Precision@k", "MAP", "exact match", "EM", "F1", "accuracy", "BLEU", "ROUGE-L", "ROUGE", "perplexity",
    "top-20 accuracy", "top-k accuracy", "latency", "throughput", "FactScore", "MAUVE", "faithfulness",
    "answer relevance", "context precision", "context recall", "hit rate", "citation precision",
    "citation recall", "win rate", "AUROC", "ECE", "Spearman correlation",
]
_ACRONYM = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:-[A-Z][A-Za-z0-9]*)+|[A-Z][a-z]*[A-Z][A-Za-z0-9]*|[A-Z]{2,}[0-9]*)\b")
_BAD_CAPS = re.compile(r"^[A-Z]{2}[a-z]")  # "REtrieval"-style emphasis, not a name
_PROPOSE = re.compile(r"\b(?:we|this paper|this work)\s+(?:propose|introduce|present|develop)s?\s+"
                      r"(?:a |an |the )?([^.,;]{3,90})", re.IGNORECASE)
_LIMIT_CUES = re.compile(r"\b(limitation|limited|however|fails?|failure|struggles?|does not|cannot|costly|"
                         r"expensive|sensitive to|bottleneck|future work|drawback|requires)\b", re.IGNORECASE)
_PAREN_ACRONYM = re.compile(r"\(([A-Z][A-Za-z0-9\-]{1,15})\)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?\s?(?:%|points?|x\b|×)")
_STOP_ACRONYMS = {"We", "The", "In", "This", "Our", "LLM", "LLMs", "QA", "NLP", "AI", "IR", "GPU", "CPU", "TPU",
                  "RAG", "CLS", "JSON", "UMAP"}


class PaperInsights(BaseModel):
    doc_id: str
    title: str
    year: int | None = None
    task: str = ""
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    results: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    contributions: list[str] = Field(default_factory=list)
    extractor: str = "rules"


def _sections(text: str) -> dict[str, str]:
    parts = re.split(r"^##\s+(.+)$", text, flags=re.MULTILINE)
    out = {"_all": text}
    for name, body in zip(parts[1::2], parts[2::2]):
        out[name.strip().lower()] = body.strip()
    return out


def _find_terms(text: str, vocab: list[str]) -> list[str]:
    found, low = [], text.lower()
    for term in sorted(vocab, key=len, reverse=True):
        pat = r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])"
        if re.search(pat, low) and not any(term.lower() in f.lower() for f in found):
            found.append(term)
    return found


class RuleBasedExtractor:
    """Deterministic extractor: gazetteers + linguistic patterns + section structure."""

    name = "rules"

    def extract(self, doc: Document) -> PaperInsights:
        secs = _sections(doc.text)
        all_text = secs["_all"]
        eval_text = " ".join(secs.get(k, "") for k in ("experiments", "results", "evaluation")) or all_text
        datasets = _find_terms(eval_text, KNOWN_DATASETS) or _find_terms(all_text, KNOWN_DATASETS)
        metrics = _find_terms(eval_text, KNOWN_METRICS) or _find_terms(all_text, KNOWN_METRICS)
        method_text = " ".join(secs.get(k, "") for k in ("abstract", "method", "introduction")) or all_text
        excluded = {d.lower() for d in datasets} | {m.lower() for m in metrics}
        excluded |= {w.lower() for name in datasets for w in name.split()}
        counts = Counter(a for a in _ACRONYM.findall(method_text)
                         if a not in _STOP_ACRONYMS and a.lower() not in excluded and len(a) > 1
                         and not _BAD_CAPS.match(a))
        methods: list[str] = []
        head = doc.title.split(":")[0].strip()
        if ":" in doc.title and len(head.split()) <= 3:  # "Self-RAG: Learning to ..." -> "Self-RAG"
            methods.append(head)
        methods += [a for a in _PAREN_ACRONYM.findall(secs.get("abstract", method_text))
                    if a.lower() not in excluded and a not in methods][:1]
        methods += [m.group(1).strip() for m in _PROPOSE.finditer(method_text)
                    if len(m.group(1).split()) <= 6][:2]
        methods += [a for a, _ in counts.most_common(6) if all(a not in m and m not in a for m in methods)]
        lim_src = secs.get("limitations", "")
        limitations = split_sentences(lim_src) if lim_src else [
            s for s in split_sentences(all_text) if _LIMIT_CUES.search(s)][:3]
        results = [s for s in split_sentences(secs.get("results", "") or eval_text) if _NUMBER.search(s)][:3]
        abstract = secs.get("abstract", all_text)
        first = split_sentences(abstract)[:1]
        contributions = [m.group(0).strip() for m in _PROPOSE.finditer(abstract)][:3]
        return PaperInsights(doc_id=doc.id, title=doc.title, year=doc.metadata.get("year"),
                             task=first[0] if first else "", methods=methods[:6], datasets=datasets[:8],
                             metrics=metrics[:8], results=results, limitations=limitations[:4],
                             contributions=contributions, extractor=self.name)


class LLMExtractor:
    name = "llm"

    def __init__(self, llm, max_chars: int = 24000) -> None:
        self.llm, self.max_chars = llm, max_chars

    def extract(self, doc: Document) -> PaperInsights:
        data = self.llm.complete_json([{"role": "system", "content": EXTRACT_SYSTEM},
                                       {"role": "user", "content": doc.text[: self.max_chars]}], max_tokens=1200)
        keys = ("task", "methods", "datasets", "metrics", "results", "limitations", "contributions")
        return PaperInsights(doc_id=doc.id, title=doc.title, year=doc.metadata.get("year"),
                             extractor=f"llm:{self.llm.name}", **{k: data[k] for k in keys if k in data})


class PaperAssistant:
    """High-level research workflows on top of a :class:`ScholarRAG` index."""

    def __init__(self, rag: ScholarRAG) -> None:
        self.rag = rag
        online = not getattr(rag.llm, "is_offline", True)
        self.extractor = LLMExtractor(rag.llm) if online else RuleBasedExtractor()
        self._fallback = RuleBasedExtractor()
        self._cache: dict[str, PaperInsights] = {}

    def search_papers(self, query: str, k: int = 5, chunk_pool: int = 40) -> list[dict]:
        """Paper-level search: aggregate chunk scores per paper (max + 0.1*sum of the rest)."""
        hits, _ = self.rag.retrieve(query, top_k=chunk_pool)
        per_doc: dict[str, list[float]] = defaultdict(list)
        best_chunk: dict[str, str] = {}
        for h in hits:
            per_doc[h.chunk.doc_id].append(h.score)
            best_chunk.setdefault(h.chunk.doc_id, h.chunk.text)
        ranked = sorted(per_doc.items(), key=lambda kv: -(max(kv[1]) + 0.1 * (sum(kv[1]) - max(kv[1]))))
        out = []
        for doc_id, scores in ranked[:k]:
            d = self.rag.documents[doc_id]
            out.append({"doc_id": doc_id, "title": d.title, "year": d.metadata.get("year"),
                        "score": round(max(scores), 4), "matched_chunks": len(scores),
                        "snippet": best_chunk[doc_id][:300]})
        return out

    def extract(self, doc_id: str) -> PaperInsights:
        if doc_id not in self._cache:
            doc = self.rag.documents[doc_id]
            try:
                self._cache[doc_id] = self.extractor.extract(doc)
            except Exception:  # noqa: BLE001 - LLM/JSON failure -> deterministic fallback
                self._cache[doc_id] = self._fallback.extract(doc)
        return self._cache[doc_id]

    def compare(self, doc_ids: list[str] | None = None, query: str | None = None, k: int = 4) -> dict:
        if not doc_ids:
            if not query:
                raise ValueError("Provide doc_ids or a query")
            doc_ids = [p["doc_id"] for p in self.search_papers(query, k=k)]
        insights = [self.extract(d) for d in doc_ids]
        table = comparison_table(insights)
        ds_counts = Counter(d for i in insights for d in set(i.datasets))
        mt_counts = Counter(m for i in insights for m in set(i.metrics))
        shared_ds = [d for d, c in ds_counts.items() if c > 1]
        shared_mt = [m for m, c in mt_counts.items() if c > 1]
        if not getattr(self.rag.llm, "is_offline", True):
            summary = self.rag.llm.chat([
                {"role": "system", "content": COMPARE_SYSTEM},
                {"role": "user", "content": "\n\n".join(i.model_dump_json() for i in insights)}], max_tokens=500)
        else:
            summary = (f"Compared {len(insights)} papers. Shared datasets: {', '.join(shared_ds) or 'none'}. "
                       f"Shared metrics: {', '.join(shared_mt) or 'none'}. Methods: "
                       + "; ".join(f"[{i.doc_id}] {', '.join(i.methods[:2]) or 'n/a'}" for i in insights) + ".")
        return {"papers": [i.model_dump() for i in insights], "table_markdown": table,
                "shared_datasets": shared_ds, "shared_metrics": shared_mt, "summary": summary}


def comparison_table(insights: list[PaperInsights]) -> str:
    def cell(items: list[str], n: int = 3) -> str:
        return ", ".join(items[:n]).replace("|", "/") or "—"

    rows = ["| Paper | Year | Methods | Datasets | Metrics | Key limitation |",
            "|---|---|---|---|---|---|"]
    for i in insights:
        lim = (i.limitations[0][:110] + "…") if i.limitations and len(i.limitations[0]) > 110 else \
            (i.limitations[0] if i.limitations else "—")
        rows.append(f"| **{i.title}** | {i.year or '—'} | {cell(i.methods)} | {cell(i.datasets)} | "
                    f"{cell(i.metrics)} | {lim.replace('|', '/')} |")
    return "\n".join(rows)


__all__ = ["KNOWN_DATASETS", "KNOWN_METRICS", "LLMExtractor", "PaperAssistant", "PaperInsights",
           "RuleBasedExtractor", "comparison_table"]
