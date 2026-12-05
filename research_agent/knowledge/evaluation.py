import html
import math
import random
import statistics
from pathlib import Path

from .store import read, write, sha, read_blocks, read_figure, get_document_manifest
from .retrieval import search_evidence


COUNTS = {"text": 30, "table": 30, "chart": 30, "cross_report_time": 20, "abstention": 10}
DEV = {"text": 10, "table": 10, "chart": 10, "cross_report_time": 7, "abstention": 3}


def character_error_rate(reference, observed):
    """Whitespace may normalize; numeric signs, punctuation and units may not."""
    reference, observed = "".join(reference.split()), "".join(observed.split())
    if not reference:
        return 0.0 if not observed else 1.0
    previous = list(range(len(observed)+1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(observed, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(left != right)))
        previous = current
    return previous[-1]/len(reference)


def compare_facts(expected, actual):
    """Exact literal tuples from a human gold inventory, not guessed chart values."""
    fields = ("entity", "metric", "period", "value_raw", "unit", "basis", "conditions")
    wanted = {f["id"]: f for f in expected}
    found = {f["id"]: f for f in actual}
    issues = []
    if len(found) != len(actual): issues.append({"code": "duplicate_fact_id"})
    for key, fact in wanted.items():
        if key not in found:
            issues.append({"code": "missing_fact", "id": key})
        else:
            for field in fields:
                if field not in fact or field not in found[key] or fact[field] != found[key][field]:
                    issues.append({"code": "fact_changed", "id": key, "field": field})
    for key in found.keys()-wanted.keys(): issues.append({"code": "unsupported_fact", "id": key})
    return {"passed": not issues, "issues": issues}


def annotation_tasks(output):
    """Create explicit, unscored annotation assignments; never fabricate gold answers."""
    output = Path(output)
    packages = sorted(output.glob("documents/*/candidate/manifest.json"))
    candidates = []
    for p in packages:
        manifest = read(p)
        blocks = read_blocks(p.parent)
        for b in blocks:
            if b.get("text", "").strip() or b.get("asset"):
                candidates.append({"document_id": manifest["document_id"], "block_id": b["block_id"],
                                   "page": b["page"], "kind": b["kind"], "has_figure": "asset" in b})
    tasks = []
    for category, count in COUNTS.items():
        pool = [c for c in candidates if (c["has_figure"] if category in {"chart", "table"} else not c["has_figure"])]
        random.Random(20261124).shuffle(pool)
        for number in range(count):
            tasks.append({"id": f"{category}-{number+1:03d}", "category": category,
                          "split": "dev" if number < DEV[category] else "test", "status": "unannotated",
                          "suggested_source": pool[number % len(pool)] if pool else None,
                          "question": "", "answer": "", "evidence": [], "relevance": {},
                          "critical": category != "abstention", "retention_required": None,
                          "annotator": "", "verified_against_original": False})
    path = output/"evaluation/annotation-tasks.json"
    if path.exists():
        raise ValueError("Annotation assignments already exist; do not overwrite work")
    write(path, {"schema": "evidence-evaluation/1", "frozen": False, "questions": tasks})
    return {"path": str(path), "count": len(tasks), "status": "awaiting_manual_annotation"}


def validate_gold(data):
    """Revalidate content, not merely a caller-supplied frozen flag."""
    questions = data["questions"]
    if len(questions) != 120 or len({q["id"] for q in questions}) != 120:
        raise ValueError("Need exactly 120 distinct questions")
    for category, count in COUNTS.items():
        group = [q for q in questions if q["category"] == category]
        if len(group) != count or sum(q["split"] == "dev" for q in group) != DEV[category]:
            raise ValueError("Category/split allocation mismatch")
    for q in questions:
        if q.get("split") not in {"dev", "test"}:
            raise ValueError("Every question must have an explicit dev/test split")
        if q["split"] == "test" and q.get("candidate_answer_seen"):
            raise ValueError("Previously exercised candidate questions cannot enter the frozen test split")
        if q["status"] != "verified" or not q["annotator"] or not q["verified_against_original"] or not q["question"] or not q["answer"]:
            raise ValueError("Gold questions must be independently verified")
        if data.get("requires_independent_review"):
            review = q.get("independent_review", {})
            if not review.get("reviewer") or review.get("approved") is not True or review.get("question_hash") != gold_question_hash(q):
                raise ValueError("Missing or stale independent source review")
        if q["category"] != "abstention" and not q["evidence"]:
            raise ValueError("Missing source evidence")
        if q["retention_required"] not in {True, False}:
            raise ValueError("Mark retention before testing")
    return questions


def freeze(source, destination):
    data = read(source)
    questions = validate_gold(data)
    data.update(frozen=True, questions_hash=sha(questions))
    if Path(destination).exists():
        raise ValueError("Frozen suite is immutable; choose new version")
    write(destination, data)
    return data["questions_hash"]


def gold_question_hash(question):
    """Bind approval to gold content, evidence mapping, scope and split."""
    fields = ("id", "category", "split", "question", "answer", "rubric", "critical",
              "retention_required", "source_refs", "evidence", "query_context")
    return sha({key: question.get(key) for key in fields})


def retrieval_metrics(gold, ranked):
    required = set(gold["evidence"])
    found = set(ranked[:20])
    recall = len(required & found)/len(required) if required else None
    relevance = gold.get("relevance") or {key: 1 for key in required}
    dcg = sum((2**relevance.get(key, 0)-1)/math.log2(i+2) for i, key in enumerate(ranked[:8]))
    ideal = sum((2**v-1)/math.log2(i+2) for i, v in enumerate(sorted(relevance.values(), reverse=True)[:8]))
    return {"recall": recall, "complete": required.issubset(found), "ndcg8": dcg/ideal if ideal else None}


def evaluate(database, suite, models=None, rerank=False):
    data = read(suite)
    if not data.get("frozen") or data["questions_hash"] != sha(data["questions"]):
        raise ValueError("A verified frozen suite is required")
    samples, latency = [], []
    def query(question):
        context = question.get("query_context", {})
        filters = {key: context[key] for key in ("principal", "date_from", "date_to", "latest") if key in context}
        return search_evidence(database, question["question"], models=models, use_reranker=rerank,
                               allow_unvalidated_reranker=rerank, **filters)
    query(data["questions"][0])
    for q in data["questions"]:
        for _ in range(3):
            result = query(q)
            latency.append(result["elapsed_ms"])
        if q["split"] != "test":
            continue
        ranked = [r["document_id"]+":"+r["block_id"] for r in result.get("recall_candidates", [])]
        sample = {"id": q["id"], "critical": q["critical"], **retrieval_metrics(q, ranked)}
        if q.get("query_context", {}).get("require_permission_denial"):
            sample["permission_denial_correct"] = (not result.get("evidence") and not ranked
                                                     and result.get("reason") == "no_authorized_evidence")
        samples.append(sample)
    recalls = [s["recall"] for s in samples if s["recall"] is not None]
    ndcg = [s["ndcg8"] for s in samples if s["ndcg8"] is not None]
    p95 = sorted(latency)[math.ceil(.95*len(latency))-1]
    return {"suite_hash": data["questions_hash"], "index_hash": sha(Path(database).read_bytes()), "reranked": rerank,
            "recall20": statistics.mean(recalls), "ndcg8": statistics.mean(ndcg),
            "critical_complete": all(s["complete"] for s in samples if s["critical"]), "p95_ms": p95,
            "permission_checks_passed": all(s.get("permission_denial_correct", True) for s in samples),
            "samples": samples, "answer_quality": "requires_separate_reader_evaluation"}


def enable_reranker(database, baseline_path, reranked_path):
    import sqlite3
    from contextlib import closing
    baseline, candidate = read(baseline_path), read(reranked_path)
    if baseline["suite_hash"] != candidate["suite_hash"]:
        raise ValueError("Evaluation suites differ")
    if baseline.get("reranked") is not False or candidate.get("reranked") is not True:
        raise ValueError("Compare distinct baseline and reranked runs")
    if baseline.get("index_hash") != candidate.get("index_hash") or baseline.get("index_hash") != sha(Path(database).read_bytes()):
        raise ValueError("Index changed since evaluation")
    if candidate["ndcg8"] < baseline["ndcg8"] or candidate["recall20"] < .95 or not candidate["critical_complete"] or candidate["p95_ms"] > 3000:
        raise ValueError("Reranker acceptance gate failed")
    with closing(sqlite3.connect(database)) as db:
        db.execute("UPDATE config SET value='true' WHERE key='rerank_enabled'")
        db.commit()
    write(str(database)+".rerank-gate.json", {"baseline": baseline, "candidate": candidate})
    return {"enabled": True}


def preview(package, destination):
    package, destination = Path(package).resolve(), Path(destination).resolve()
    m = get_document_manifest(package)
    pieces = []
    for block in read_blocks(package):
        image = ''
        if block.get("asset"):
            uri = Path(read_figure(package, block["block_id"], exact_region=True)["path"]).as_uri()
            image = f'<img src="{html.escape(uri, quote=True)}" loading="lazy">'
        pieces.append(f'<article id="{html.escape(block["block_id"])}"><h3>{html.escape(block["block_id"])} / 来源页 {block["page"]}</h3>{image}<pre>{html.escape(block.get("text", ""))}</pre></article>')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src file:; style-src \'unsafe-inline\'"><style>body{max-width:1100px;margin:auto;font:16px/1.6 sans-serif}img{max-width:100%}pre{white-space:pre-wrap}article{border-bottom:1px solid #ccc;padding:12px}</style><h1>'+html.escape(m["title"])+"</h1><p>待验收候选；不代表已通过图表完整性或 AI 读取验证。</p>"+''.join(pieces), encoding="utf-8")
    return str(destination)
