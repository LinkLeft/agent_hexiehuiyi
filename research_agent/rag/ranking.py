"""First-pass fusion at the source block boundary."""

import math
import re
from collections import Counter, defaultdict
from itertools import islice

from ..knowledge.retrieval import tokenize


FIRST_PASS_POLICY = 'semantic_blocks/1'
CHANNEL_LIMIT = 60
FUSION_LIMIT = 60
CHANNEL_WEIGHTS = {'text': 1.0, 'semantic': 1.0, 'ocr': .55, 'context': .85, 'passage': .58}
_REQUEST_ROLES = {
    'publication_line': re.compile(
        r'\b(?:publication|published|issued|report date|time\s?zone)\b|发布日期|报告日期|发布时间|时区', re.I),
    'table_group': re.compile(
        r'\b(?:table|financial model|financial summary|earnings variance)\b|财务模型|表格|偏差表|财务表|数据表', re.I),
    'visual_group': re.compile(
        r'\b(?:chart|figure|plot|curve|axis|stacked|legend)\b|图表|折线|堆叠|柱状|曲线|坐标轴|图例', re.I),
}


def distinct_matching_entries(rows, limit=CHANNEL_LIMIT):
    """Keep the best row of each independently citable block in a channel."""
    seen = set()
    for entry_id, document_id, block_id in rows:
        key = (document_id, block_id)
        if key in seen:
            continue
        seen.add(key)
        yield entry_id, key
        if len(seen) >= limit:
            break


def fuse_channels(channels):
    """One vote per source block per channel, even for long multi-row evidence."""
    score = defaultdict(float)
    representations = defaultdict(lambda: defaultdict(float))
    for name, ranked in channels:
        for rank, (entry_id, group) in enumerate(islice(ranked, CHANNEL_LIMIT)):
            contribution = CHANNEL_WEIGHTS[name] / (36 + rank)
            score[group] += contribution
            representations[group][entry_id] += contribution
    # Keep the set of independently retrieved chunks for this block. Coverage
    # can inspect those hits but can never grant rank credit to its neighbours.
    chosen = sorted(score, key=lambda key: (-score[key], key))[:FUSION_LIMIT]
    reps = {group: sorted(representations[group],
            key=lambda key: (-representations[group][key], key)) for group in chosen}
    return {group: score[group] for group in chosen}, reps


def order_blocks(query, base_scores, hits_by_block, entries, contexts):
    """Prefer complementary query terms and explicit, matching source roles."""
    wanted = set(tokenize(query).split())
    roles = {role for role, pattern in _REQUEST_ROLES.items() if pattern.search(query)}
    token_hits = {}
    role_hits = {}
    freq = Counter()
    for group, hits in hits_by_block.items():
        found = set()
        text_roles = set()
        for key in hits:
            context = contexts.get(key, {})
            text = entries[key]['text'] + ' ' + context.get('terms', '')
            found |= wanted.intersection(tokenize(text).split())
            if context.get('role') in roles:
                text_roles.add(context['role'])
            if 'table_group' in roles and entries[key]['kind'] == 'table':
                text_roles.add('table_group')
            # Explicit kind chart only. An unknown image is not presumed to
            # be a graph when the source didn't mark it or give it context.
            if 'visual_group' in roles and entries[key]['kind'] == 'chart':
                text_roles.add('visual_group')
        token_hits[group] = found
        role_hits[group] = text_roles
        freq.update(found)

    # Estimate rarity from the bounded candidate pool. A company name
    # repeated in headers has less influence than a distinctive period or
    # table field. Terms absent from every candidate are not evidence.
    weights = {t: math.log1p(len(base_scores) / count) for t, count in freq.items()}
    normalizer = sum(weights.values()) or 1
    fused = {}
    rank = {}
    for group, hits in hits_by_block.items():
        representative = hits[0]
        term_score = sum(weights[t] for t in sorted(token_hits[group])) / normalizer
        role_bonus = .48 if role_hits[group] and token_hits[group] else 0
        fused[representative] = base_scores[group]
        rank[representative] = base_scores[group] + (.56 * term_score + role_bonus) / 36
    return sorted(rank, key=lambda key: (-rank[key], key)), rank, fused


def diversify_delivery(query, ranked, entries, contexts, passages, preferred=()):
    """Order the existing top-20 for reading, using only actual selectable blocks.

    A layout hint may group near-identical candidates for diversity. It never
    adds a neighbour, inferred quote or synthetic evidence to the bundle.
    """
    if len(ranked) <= 1:
        return ranked
    wanted = set(tokenize(query).split())
    requested_roles = {role for role, pattern in _REQUEST_ROLES.items() if pattern.search(query)}
    features, frequency = {}, Counter()
    for hit in ranked:
        key = hit['entry_id']
        entry = entries[key]
        context = contexts.get(key, {})
        tokens = set(tokenize(entry['text']).split())
        matched = tokens & wanted
        frequency.update(matched)
        role = context.get('role')
        if role is None:
            role = {'chart': 'visual_group', 'table': 'table_group'}.get(entry['kind'])
        features[key] = (matched, role, set(passages.get(key, ())))
    weights = {term: math.log1p(len(ranked) / count) for term, count in frequency.items()}
    total = sum(weights.values()) or 1
    head = max((row['score'] for row in ranked), default=1) or 1
    remaining = list(ranked)
    ordered = []
    covered_terms, covered_roles = set(), set()
    by_id = {hit['entry_id']: hit for hit in ranked}
    preferred = [key for key in preferred if key in by_id]
    while remaining:
        def gain(hit):
            terms, role, anchors = features[hit['entry_id']]
            novel = sum(weights[t] for t in sorted(terms - covered_terms)) / total
            role_gain = .14 if role in requested_roles - covered_roles else 0
            redundant = 0.0
            if anchors and terms:
                for previous in ordered:
                    if previous['document_id'] != hit['document_id']:
                        continue
                    old_terms, _, old_anchors = features[previous['entry_id']]
                    if anchors & old_anchors and old_terms:
                        ratio = len(terms & old_terms) / len(terms | old_terms)
                        redundant = max(redundant, .14 * ratio)
            return hit['score'] / head + .22 * novel + role_gain - redundant
        winner = by_id[preferred.pop(0)] if preferred else max(remaining, key=gain)
        remaining.remove(winner)
        ordered.append(winner)
        terms, role, _ = features[winner['entry_id']]
        covered_terms.update(terms)
        covered_roles.add(role)
    return ordered


def preserve_direct_head(merged, direct, entries, head_size=8):
    """Protect high-confidence direct evidence from lexical passage crowding."""
    by_group = {(entries[key]['doc'], entries[key]['block']): key for key in merged}
    direct = [by_group[group] for key in direct
              if (group:=(entries[key]['doc'], entries[key]['block'])) in by_group]
    head = direct[:head_size]
    protected = set(head)
    return head + [key for key in merged if key not in protected], direct
