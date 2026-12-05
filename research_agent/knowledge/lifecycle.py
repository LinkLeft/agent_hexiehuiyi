import calendar
from datetime import date


def calendar_before(day, months):
    total = day.year * 12 + day.month - 1 - months
    year, month = divmod(total, 12)
    month += 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def classify(metadata, as_of):
    now = date.fromisoformat(as_of)
    issues = []
    published = metadata.get("published_at")
    effective = date.fromisoformat((published or metadata["ingested_at"])[:10])
    source = metadata.get("date_source", "ingestion_fallback") if published else "ingestion_fallback"
    if effective > now or metadata.get("date_conflict"):
        return {"tier": "needs_review", "effective_date": effective.isoformat(), "date_source": source,
                "issues": ["future_or_conflicting_date"], "as_of": as_of}
    if effective <= calendar_before(now, 12):
        tier, rule = "very_old", "calendar_year"
    else:
        earnings = metadata.get("latest_earnings")
        valid = earnings and earnings.get("source") and metadata.get("primary_company")
        if valid and date.fromisoformat(earnings["date"]) <= now:
            tier = "new" if effective >= date.fromisoformat(earnings["date"]) else "old"
            rule = "verified_earnings"
        else:
            if valid:
                issues.append("future_earnings_ignored")
            tier = "new" if effective > calendar_before(now, 3) else "old"
            rule = "calendar_quarter_fallback"
    return {"tier": tier, "rule": rule, "effective_date": effective.isoformat(),
            "date_source": source, "issues": issues, "as_of": as_of}


def validate_retention(blocks, proposal, tier):
    """Fail closed: semantic deletion needs independently reviewed fact/evidence mapping."""
    ids = {b["block_id"] for b in blocks}
    keep = set(proposal["keep_ids"])
    drops = {x["block_id"]: x for x in proposal.get("omissions", [])}
    if keep & drops.keys() or keep | drops.keys() != ids:
        raise ValueError("Each block must be retained or explicitly omitted exactly once")
    if len(drops) != len(proposal.get("omissions", [])):
        raise ValueError("Duplicate omissions")
    if tier == "new" and drops:
        raise ValueError("New reports cannot drop content")
    for dropped in drops.values():
        if not dropped.get("reason") or not dropped.get("category"):
            raise ValueError("Missing deletion rationale")
        if tier == "old":
            target = dropped.get("equivalent_to")
            if target not in keep:
                raise ValueError("Old-report omission needs retained equivalent evidence")
    for block in blocks:
        if block["block_id"] in keep:
            dependencies = set(block.get("related_ids", []))
            if not dependencies.issubset(keep):
                raise ValueError("Cannot discard a retained block's supporting evidence")
    facts = proposal.get("facts", [])
    if not facts or not proposal.get("reviewer") or not proposal.get("independent_review_pass"):
        raise ValueError("Fact inventory and independent review required")
    for fact in facts:
        if not fact.get("statement") or not fact.get("evidence_ids") or not set(fact["evidence_ids"]).issubset(ids):
            raise ValueError("Invalid fact evidence")
        if (tier != "very_old" or fact.get("core")) and not set(fact["evidence_ids"]).intersection(keep):
            raise ValueError("Required fact lost")
    return keep
