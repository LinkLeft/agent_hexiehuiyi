"""Bounded completion using only source-declared relationships."""
from ..knowledge.store import evidence_closure


def block_ids(items):
    return {f"{item['document_id']}:{block['block_id']}" for item in items
            for block in item['requested'] + item['related'] if not block.get('status')}


def visual_ids(items):
    return {f"{item['document_id']}:{key}" for item in items for key in item['primary_visual_resources']}


def complete_links(blocks, read):
    """Add first-hop context explicitly attached to non-visual source blocks.

    The visual closure already follows declared owners and figure membership.
    A related footnote or header can exist on a textual source block as well.
    Those links do not imply any relationship to nearby unlinked text.
    """
    closure = evidence_closure(blocks, read)
    known = {b['block_id'] for b in closure['requested'] + closure['related']}
    linked = list(dict.fromkeys(key for block in blocks if not block.get('asset')
                               for key in (*block.get('related_ids', []), *block.get('context_ids', []))
                               if key not in known))
    if not linked:
        return closure
    linked_blocks = read(linked[:16])
    # Nonvisual shared notes can belong to several figures. Only expand a
    # visual group here when that actual group ID was explicitly linked.
    context = evidence_closure([b for b in linked_blocks if b.get('asset')], read)
    extra = {b['block_id']: b for b in linked_blocks + context['related']
             if b['block_id'] not in known}
    return {**closure, 'related': closure['related'] + list(extra.values()),
            'visual_resources': sorted(set(closure['visual_resources']) | set(context['visual_resources'])),
            'primary_visual_resources': sorted(set(closure['primary_visual_resources']) | set(context['primary_visual_resources'])),
            'unresolved_ids': sorted(set(closure['unresolved_ids']) | set(context['unresolved_ids']) |
                                     {b['block_id'] for b in linked_blocks if b.get('status') in {'not_found','discarded_by_policy'}}),
            'deferred_context_ids': linked[16:],
            'requires_vision': closure['requires_vision'] or context['requires_vision'] or
                               any(b.get('requires_vision') for b in linked_blocks)}


def linked_context_pages(manifest, blocks):
    context = manifest.get('page_context') or {}
    if not context.get('full_page_pixels_verified') or manifest.get('omissions') or 180 not in context.get('verified_dpi', []):
        return []
    available = {page['page'] for page in context.get('pages', [])}
    cited = {b['page'] for b in blocks if 'page' in b}
    cited.update(region['page'] for b in blocks for region in b.get('regions', []) if 'page' in region)
    return sorted(available & cited)


def requested_documents(plan, question, user_filters):
    """Return explicit sides of this question without guessing from report content."""
    scope = question.get('filters', {})
    requested = scope.get('document_ids', [])
    user_docs = user_filters.get('document_ids', [])
    if not requested and plan['task_type'] in {'comparison', 'change'} and len(plan['subquestions']) == 1:
        # Entity/source/period filters can intentionally select only one side.
        if not any(scope.get(k) for k in ('entities', 'sources', 'data_periods', 'published_from', 'published_to', 'as_of')):
            requested = user_docs
    return list(dict.fromkeys(did for did in requested if not user_docs or did in user_docs))
