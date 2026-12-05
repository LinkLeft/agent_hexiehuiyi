"""Select original evidence from a scoped, immutable first-pass ranking."""

import math
import re
from collections import Counter

from ..knowledge.retrieval import tokenize
from .completion import block_ids, visual_ids
from .route_types import EVIDENCE_TYPES


DELIVERY_POLICY = 'typed_budgeted/3'
_HEADING = re.compile(r'^\s*(?:(?:exhibit|figure|table|chart)\s*\d+\b|[图表]\s*\d+)', re.I)
_LABEL_ROLES = {'caption', 'section_header', 'page_header', 'page_footer', 'title'}
_NARRATIVE_ROLES = {'text', 'paragraph', 'list_item', 'footnote'} | _LABEL_ROLES
_SOURCE_VALUE = re.compile(r'(?:[$€£¥]\s*\d|\d+(?:\.\d+)?\s*(?:%|×|x\b)|\b\d+\.\d+\b)', re.I)
_WEAK_QUERY_TERMS = {'the', 'of', 'in', 'a', 'for', 'and', 'report', 'chart', 'figure', 'table', '图', '表', '报告'}


def _source_body(block):
    text = block.get('text', '') or ''
    narrative = block.get('kind') == 'text' or block.get('role') in _NARRATIVE_ROLES
    return text if (narrative and block.get('extraction') != 'ocr_candidate'
                    and not block.get('source_overlay') and not block.get('status')) else ''


def _useful_visual(block):
    if block.get('status') or block.get('source_overlay'):
        return False
    if block.get('kind') == 'table' and block.get('structured_verified') and block.get('table'):
        return True
    if not block.get('asset'):
        return False
    if block.get('kind') in {'table', 'chart'}:
        return True
    rect = block.get('bbox') or ()
    return (len(rect) == 4 and rect[2] - rect[0] >= 65 and rect[3] - rect[1] >= 34
            and not block.get('role') in {'page_header', 'page_footer', 'logo'})


def _features(row, rank, query_terms):
    hit, closure, entry, context = (row[key] for key in ('hit', 'closure', 'entry', 'context'))
    root = closure['requested'][0]
    doc = hit['document_id']
    available = set()
    native = _source_body(root)
    label = root.get('role') in _LABEL_ROLES or context.get('role') == 'section_heading' or bool(_HEADING.match(native))
    rect = root.get('bbox') or ()
    short_label = bool(native and len(native) <= 150 and len(rect) == 4 and 0 < rect[3] - rect[1] <= 19)
    if native:
        available.add('text')
    primary = set(closure['primary_visual_resources'])
    visual = any(_useful_visual(b) for b in closure['requested'] + closure['related']
                 if b['block_id'] in primary or b is root)
    if visual:
        available.add('visual')
    owned = bool((root['block_id'] in primary or root.get('structured_verified')) and _useful_visual(root))
    original_terms = query_terms & set(tokenize(native or entry['text']).split())
    # The extra contextual words may help choose among candidates. They are
    # never promoted to the evidence/citation bundle or marked as a fact.
    hints = query_terms & set(tokenize(context.get('terms', '')).split())
    return {'identity': hit['evidence_id'], 'doc': doc, 'page': root.get('page'),
            'rank': rank, 'row': row, 'types': available,
            'owned': owned, 'label': label, 'anchor_label': label or short_label,
            'native': native, 'terms': original_terms, 'hint_terms': hints,
            'anchor_ids': set(context.get('source_ids', ())) - {root['block_id']},
            'ids': {doc+':'+b['block_id'] for b in closure['requested']+closure['related'] if not b.get('status')},
            'visuals': {doc+':'+key for key in primary}}


def select_typed_delivery(query, ranked, quota, preferred_type=None, preferred_documents=(), prior=()):
    """Preserve raw rank, source scope and slot budget while curating the reader bundle."""
    if type(quota) is not int or not 1 <= quota <= 8 or len(ranked) > 20:
        raise ValueError('Typed delivery requires a valid quota and at most 20 ranked blocks')
    if preferred_type is not None and (not isinstance(preferred_type, str) or preferred_type not in EVIDENCE_TYPES):
        raise ValueError('Unknown evidence type')
    query_terms = set(tokenize(query).split()) - _WEAK_QUERY_TERMS
    pool = [_features(row, rank, query_terms) for rank, row in enumerate(ranked, 1)]
    token_frequency = Counter(term for f in pool for term in f['terms'] | f['hint_terms'])
    weights = {t: math.log1p(len(pool) / n) for t, n in token_frequency.items()}
    normalizer = sum(weights.values()) or 1
    by_identity = {f['identity']: f for f in pool}
    if len(by_identity) != len(pool):
        raise ValueError('Duplicate candidate IDs in the ranked list')

    prior_blocks, prior_visuals = block_ids(prior), visual_ids(prior)
    covered, covered_visuals = set(prior_blocks), set(prior_visuals)
    covered_terms = {t for evidence in prior for block in evidence['requested']
                     for t in tokenize(_source_body(block)).split() if t in query_terms}
    sides = list(dict.fromkeys(preferred_documents))
    represented = {item['doc'] for item in pool if item['identity'] in prior_blocks}
    selected = []
    reason = {}
    ranked_labels = {k: f for k, f in by_identity.items() if f['anchor_label'] and f['native']}
    visual_pages = {(f['doc'], f['page']) for f in pool if f['owned'] and f['page'] is not None}
    # Keep a small number of highly ranked, directly matching companion blocks
    # from the same page as a candidate exhibit. They remain independently citable.
    companion_ids = {
        f['identity'] for f in pool[:min(2, quota - 1)]
        if preferred_type == 'visual' and 'visual' not in f['types']
        and (f['doc'], f['page']) in visual_pages and f['terms']
        and (len(f['terms']) >= 2 or _SOURCE_VALUE.search(f['native']))
    }

    def score(item):
        if preferred_type is None:
            # Mixed questions have no reliable modality preference.
            return -item['rank']
        direct = item['terms']
        inherited = item['hint_terms'] - direct
        direct_score = sum(weights[t] for t in sorted(direct)) / normalizer
        inherited_score = sum(weights[t] for t in sorted(inherited)) / normalizer
        novelty = sum(weights[t] for t in sorted(direct - covered_terms)) / normalizer
        relevance = 1 / (1 + .07 * (item['rank'] - 1))
        rank_score = .66 * relevance + .30 * direct_score + .12 * inherited_score + .19 * novelty
        if preferred_type == 'text' and item['label']:
            rank_score -= .20
        if preferred_type == 'visual' and item['owned']:
            rank_score += .19
            # A highly ranked original caption can help find its actual image
            # via index location hints, without asserting a source relationship.
            labels = [ranked_labels[item['doc']+':'+key] for key in item['anchor_ids']
                      if item['doc']+':'+key in ranked_labels]
            caption = max((sum(weights[t] for t in sorted(f['terms'])) / normalizer
                           / (1 + .065 * (f['rank'] - 1)) for f in labels), default=0)
            rank_score += .65 * caption
        return rank_score

    remaining = list(pool)
    while remaining and len(selected) < quota:
        eligible = []
        for item in remaining:
            if item['ids'] <= covered and item['visuals'] <= covered_visuals:
                reason[item['identity']] = 'covered_by_prior' if item['ids'] <= prior_blocks and item['visuals'] <= prior_visuals else 'covered_by_selected'
            elif item['visuals'] and item['visuals'] <= covered_visuals and not item['native']:
                # A low-value OCR/graphic component of a delivered figure
                # must not take another slot. Literal captions/notes remain
                # independently selectable if they were not actually included.
                reason[item['identity']] = 'duplicate_figure_member'
            else:
                eligible.append(item)
        if not eligible:
            break
        missing = {doc for doc in sides if doc not in represented}
        reserved = [f for f in eligible if f['doc'] in missing]
        choices = reserved or eligible
        if preferred_type:
            companions = [f for f in choices if f['identity'] in companion_ids]
            compatible = [f for f in choices if preferred_type in f['types']]
            if preferred_type == 'text':
                body = [f for f in compatible if not f['label']]
                if body:
                    compatible = body
            choices = companions or compatible or choices
        winner = max(choices, key=lambda f: (score(f), -f['rank']))
        selected.append(winner)
        reason[winner['identity']] = 'selected'
        represented.add(winner['doc'])
        covered.update(winner['ids'])
        covered_visuals.update(winner['visuals'])
        covered_terms.update(winner['terms'])
        remaining = [f for f in eligible if f is not winner]

    # Report each actual candidate even after the quota has been reached.
    for item in remaining:
        status = 'covered_by_selected' if item['ids'] <= covered and item['visuals'] <= covered_visuals else 'not_selected_budget'
        if status == 'not_selected_budget' and item['visuals'] and item['visuals'] <= covered_visuals and not item['native']:
            status = 'duplicate_figure_member'
        reason.setdefault(item['identity'], status)
    trace = {'policy': DELIVERY_POLICY, 'requested_evidence_type': preferred_type, 'quota': quota,
        'requested_documents': sides, 'missing_requested_documents': [doc for doc in sides if doc not in represented],
        'selected_ids': [f['identity'] for f in selected],
        'candidates': [{'evidence_id': f['identity'], 'raw_rank': f['rank'], 'available_types': sorted(f['types']),
                        'figure_ids': sorted(f['visuals']), 'disposition': reason[f['identity']]} for f in pool]}
    skipped = [key for key, status in reason.items() if status.startswith('covered_by_')]
    return [f['row'] for f in selected], skipped, trace
