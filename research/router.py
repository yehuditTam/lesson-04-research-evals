"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Start by running the all-Haiku configuration (python bench.py --config haiku) and reading, per category,
    where Haiku fails. Then write rules that send those questions to Sonnet. Look at the questions themselves
    (evals/tasks.jsonl): what do the hard ones have in common?"""
    # Rule 1 - several parts (synthesis): Haiku answers a multi-part question as if it had one part.
    if len(split_parts(question)) > 1:
        return SONNET
    # Rule 2 - a comparison: needs both sides found and kept apart.
    if COMPARE.search(question):
        return SONNET
    # Rule 3 - a topic that has a superseded document (price lists 2024/2025, warranty 2023/2025):
    # Haiku misses half the time that a document was replaced, and cites the old number.
    if VERSIONED_TOPIC.search(question):
        return SONNET
    # Everything else (one fact, a warning code, a spec): Haiku does as well as Sonnet, at ~5% of the cost.
    return HAIKU


COMPARE = re.compile(r"\bבין\b|לעומת|הבדל|השתנה|שונה|משתנה|השוואה")
VERSIONED_TOPIC = re.compile(r"מחיר|עולה|עלות|דמי|תשלום|אחריות")


def straight_to_strong(question: str) -> bool:
    """For the "hybrid" configuration: questions Haiku is known to fail go straight to Sonnet, without the
    Haiku attempt. A multi-part question was escalated in every trial of the cascade: paying for Haiku first only
    added cost and pushed p95 over the limit. A comparison: when Haiku drops one side of it, no cheap check
    can see what is missing (c01 lost a vital fact this way)."""
    return len(split_parts(question)) > 1 or bool(COMPARE.search(question))


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    question, report = result.get("question", ""), result.get("report", "")
    cited = [c["doc_id"] for c in result.get("citations", [])]
    fetched = set(result.get("fetched", []))
    docs = corpus().docs

    # 1. A citation of a page that was never opened (or does not exist): invented.
    ghost = [d for d in cited if d not in fetched or d not in docs]
    if ghost:
        return True, f"cites a page it did not open: {', '.join(ghost)}"

    # 2. A citation of a superseded document, when the question did not ask about that period
    #    (the question names no year that appears in the document's id or title). Haiku's typical stale mistake.
    years_asked = set(re.findall(r"20\d\d", question))
    stale = [d for d in cited if docs[d].status == "superseded"
             and not years_asked & set(re.findall(r"20\d\d", d + docs[d].title))]
    if stale:
        return True, f"cites a superseded document: {', '.join(stale)}"

    # 3. A forum or listicle cited: the prompt forbids it.
    low = [d for d in cited if docs[d].kind in {"forum", "listicle"}]
    if low:
        return True, f"cites a low-tier source: {', '.join(low)}"

    # 4. A multi-part question answered with fewer statements than parts. A "not found" line counts as an answer
    #    to a part: saying what is missing is the right behaviour.
    body = report.partition("מקורות:")[0]
    statements = [ln for ln in body.splitlines() if re.search(r"\[\d+\]", ln) or GAP in ln]
    parts = split_parts(question)
    if len(parts) > 1 and len(statements) < len(parts):
        return True, f"{len(parts)} parts, {len(statements)} statements"

    # 5. Nothing cited, and no explicit "not found": an unsupported answer.
    if not cited and GAP not in report:
        return True, "no citations and no 'not found'"

    return False, ""
