"""Source-faithful reader contract: cues are references, never generated facts."""
import re

VERSION = 'evidence-faithfulness/4'
INSTRUCTIONS = '''Before finalizing each answer, draft it, then verify it against the supplied source evidence.
1. Preserve epistemic strength and scope: may/might/could/likely/seems/expected and Chinese equivalents are not certainties. Preserve if/unless, time windows, assumptions, exclusions, entities and periods. A risk or forecast is not an observed event. For relevant qualifying clauses, record a short exact source quote, its reference, the corresponding final answer phrase and whether its meaning is preserved. Do not merely tick a generic box.
2. For any methodological or quantitative formula involved in the question, inspect the complete formula together with adjacent definitions, stated ranges/scales, units, legends and footnotes. Check whether they agree. If the source conflicts with itself, explicitly report the competing source statements with references; do not silently correct either, average them or omit the conflict. Do not infer missing multiplication factors or exact chart values.
3. Preserve original numeric strings, signs, entities, periods, units and denominators. If a unit is inferred from another table or passage, say it is an inference and cite that evidence. If unavailable, return the literal value and identify the missing unit rather than guessing.
4. Check full chart/table context, including title, axes, legend, headers, captions and notes. If insufficient, use an authorized full-page fallback and record why, the pre-fallback answer, and the final answer separately.
5. Distinguish an observed number, the author's tentative interpretation, and your own explanatory hypothesis. Suggests/indicates/is consistent with do not prove a cause. Preserve the source's evidential strength in the FINAL answer, not only in your checklist. If displayed numbers do not reproduce a stated percentage, report both; rounding, undisclosed precision or a different denominator are only possible explanations unless the source confirms them. Do not invent an explanation to resolve a discrepancy.
6. Record inferred explanatory claims in evidence_checks.inferences as final_phrase, support (source_confirmed or hypothesis), source_refs, and limitation_phrase. For a hypothesis, the exact final_phrase must itself say may/might/could/possibly/可能/或许/未证实, and the final answer must contain limitation_phrase. Empty inferences is permitted only when the answer introduces no explanatory inference. Re-read the final prose after checking, including any optional extra explanation. A checklist cannot repair a stronger claim left in the final prose.
Return answer_draft and evidence_checks: qualifiers (source_ref/source_quote/answer_phrase/preserved), inferences, formula_consistency (applicable/status/source_refs/explanation), unit_check (status/source_refs/explanation), self_check_completed. These are actual checks by the reader, not automated truth certification. Allowed formula statuses: not_applicable, consistent, source_conflict, uncertain. Allowed unit statuses: not_applicable, explicit, inferred_with_citation, missing, mixed. Final answer must incorporate material limitations discovered by the checks. Do not claim human acceptance.'''

_MODAL = re.compile(r'\b(?:can|may|might|could|likely|unlikely|seems?|appears?|expects?|expected|forecast|assumptions?|if|unless|excluding|subject to|potential|suggests?|suggesting|indicates?|consistent with)\b|可能|预计|预期|假设|如果|除非|剔除|不确定|暗示|迹象', re.I)
_FORMULA = re.compile(r'=|min[ -]?max|normaliz|归一化|公式', re.I)
_UNIT = re.compile(r'\b(?:million|billion|trillion|bps|ppt|basis points|per share)\b|单位|百分|亿元|万元|口径', re.I)


def evidence_cues(blocks):
    """Flag literal source blocks for attention, without deciding what is true."""
    result=[]
    for block in blocks:
        text=block.get('text','')
        categories=[]
        for name,pattern in (('qualifier_or_condition',_MODAL),('formula_or_scale',_FORMULA),('unit_or_basis',_UNIT)):
            if pattern.search(text):categories.append(name)
        if categories:
            result.append({'block_id':block['block_id'],'page':block.get('page'),'checks':categories})
    return result


def reading_requirements(blocks):
    return {'policy_version':VERSION,'instructions':INSTRUCTIONS,'source_cue_references':evidence_cues(blocks),
            'cue_semantics':'Lexical attention hints only. Inspect the actual source; these do not assert a conflict or supply an answer.'}


def modality_risks(answer):
    """Conservative lexical flags on declared quote/claim pairs, not semantic scoring."""
    risks=[]
    tentative=re.compile(r'\b(?:can|may|might|could|suggests?|suggesting|possibly|potential)\b|可能|或许|暗示',re.I)
    strong=re.compile(r'\b(?:will|definitely|certainly|proves?)\b|会|必然|一定|肯定|必定|证明|表明',re.I)
    qualified=re.compile(r'\b(?:can|may|might|could|possibly|possible|suggests?|suggesting|unconfirmed|not prove)\b|可能|或许|也许|有时|不一定|未必|可以|能够|暗示|提示|迹象|不证明|不能证明|未证实',re.I)
    for item in answer.get('evidence_checks',{}).get('qualifiers',[]):
        quote=item.get('source_quote','');phrase=item.get('answer_phrase','')
        if tentative.search(quote) and strong.search(phrase) and not qualified.search(phrase):
            risks.append({'source_ref':item.get('source_ref'),'source_quote':quote,'answer_phrase':phrase,
                          'reason':'Tentative source paired with unqualified decisive wording; recheck final prose.'})
    return risks


def validate_reader_checks(answer, policy_version=None):
    """Validate the explicit review record, not the semantic truth of the answer."""
    if not isinstance(answer.get('answer_draft'),str) or not answer['answer_draft'].strip():
        raise ValueError('Actual draft answer required')
    checks=answer.get('evidence_checks',{})
    if checks.get('self_check_completed') is not True:raise ValueError('Reader self-check not completed')
    qualifiers=checks.get('qualifiers')
    if not isinstance(qualifiers,list):raise ValueError('Explicit qualifier check list required')
    for item in qualifiers:
        if not all(isinstance(item.get(k),str) and item[k].strip() for k in ('source_ref','source_quote','answer_phrase')):
            raise ValueError('Qualifier check requires actual source and answer phrase')
        if item.get('preserved') is not True:raise ValueError('Unresolved qualifier change')
    formula=checks.get('formula_consistency',{})
    if type(formula.get('applicable')) is not bool or formula.get('status') not in {'not_applicable','consistent','source_conflict','uncertain'}:
        raise ValueError('Formula consistency record required')
    if formula['applicable'] == (formula['status']=='not_applicable'):
        raise ValueError('Formula applicability and status disagree')
    unit=checks.get('unit_check',{})
    if unit.get('status') not in {'not_applicable','explicit','inferred_with_citation','missing','mixed'}:
        raise ValueError('Unit check required')
    for entry in (formula,unit):
        if not isinstance(entry.get('source_refs'),list) or not isinstance(entry.get('explanation'),str):
            raise ValueError('Source references and explanation required')
        if entry['status']!='not_applicable' and (not entry['source_refs'] or not entry['explanation'].strip()):
            raise ValueError('Applicable check requires source evidence')
    if policy_version == VERSION:
        if modality_risks(answer):
            raise ValueError('Unresolved tentative-to-certain wording in final answer')
        inferences = checks.get('inferences')
        if not isinstance(inferences, list):
            raise ValueError('Explicit explanatory inference list required for current policy')
        final = answer.get('answer', '')
        for inference in inferences:
            phrase = inference.get('final_phrase', '')
            if not phrase or phrase not in final:
                raise ValueError('Inference must point to actual final prose')
            if inference.get('support') not in {'source_confirmed', 'hypothesis'} or not inference.get('source_refs'):
                raise ValueError('Inference requires support type and evidence references')
            if inference['support'] == 'hypothesis':
                limitation = inference.get('limitation_phrase', '')
                if not re.search(r'\b(?:may|might|could|possibly|possible|unconfirmed)\b|可能|或许|未证实', phrase, re.I):
                    raise ValueError('Hypothesis lacks uncertainty in final prose')
                if not limitation or limitation not in final:
                    raise ValueError('Hypothesis needs an explicit source limitation in final prose')
    return True
