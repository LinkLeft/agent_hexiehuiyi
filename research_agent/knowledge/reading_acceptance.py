"""Audit paired reading records; never generate answers or impersonate a reviewer.

Hashes detect stale artifacts. Reader independence and human identity are explicit
attestations, not cryptographic proof of who operated the local machine.
"""
import argparse
from pathlib import Path

from .store import read, write, sha
from .evaluation import validate_gold, gold_question_hash


def validate_formal_suite(data):
    questions = validate_gold(data)
    if data.get('frozen') is not True or data.get('questions_hash') != sha(questions):
        raise ValueError('Formal reading requires an intact frozen suite')
    if data.get('requires_independent_review') is not True:
        raise ValueError('Formal reading requires independent source review')
    for q in questions:
        review = q.get('independent_review', {})
        if (review.get('reviewer_kind') != 'human' or not review.get('response_hash')
                or not q.get('source_review', {}).get('independent_human_verified')):
            raise ValueError('Human source review is required before formal reading')
        if not q.get('source_refs'):
            raise ValueError('Every formal question needs source identity and scope')
    return {q['id']: q for q in questions if q['split'] == 'test'}


def _load(root, reference):
    if not isinstance(reference, dict) or not reference.get('path') or not reference.get('sha256'):
        raise ValueError('Every evidence reference needs path and sha256')
    path = Path(reference['path'])
    path = path if path.is_absolute() else root/path
    if sha(path.read_bytes()) != reference['sha256']:
        raise ValueError('Changed evidence artifact: ' + str(path))
    return read(path), path


def _indexed(rows, ids, label):
    if not isinstance(rows, list) or any(not isinstance(r, dict) or 'id' not in r for r in rows):
        raise ValueError('Invalid ' + label)
    result = {r['id']: r for r in rows}
    if len(result) != len(rows) or set(result) != set(ids):
        raise ValueError(label + ' must cover every frozen test question exactly once')
    return result


def _task(task, path, side, suite, questions):
    if (task.get('side') != side or task.get('split') != 'test'
            or task.get('suite_questions_hash') != suite['questions_hash']):
        raise ValueError('Reader task does not match the formal suite/side')
    records = _indexed(task.get('questions'), questions, 'Reader tasks')
    bindings = task.get('document_bindings', {})
    for qid, q in questions.items():
        item = records[qid]
        if (item.get('question') != q['question'] or item.get('query_context', {}) != q.get('query_context', {})
                or item.get('answer') is not None or 'rubric' in item):
            raise ValueError('Reader task must contain the original question without gold answers')
        for ref in q['source_refs']:
            did = ref['document_id']
            if (bindings.get(did, {}).get('source_hash') != ref['source_hash']
                    or bindings[did].get('package_hash') != q['independent_review'].get('mapping_package_hashes', {}).get(did)):
                raise ValueError('Reader task package/source differs from reviewed gold mapping')
        denied = bool(q.get('query_context', {}).get('require_permission_denial'))
        files = item.get('read_evidence', [])
        if denied:
            if item.get('access_status') != 'denied' or files:
                raise ValueError('Permission-denied task must expose no document evidence')
            continue
        expected = {(r['document_id'], r['page']) for r in q['source_refs']}
        if item.get('access_status') != 'authorized' or {(r['document_id'], r['page']) for r in files} != expected:
            raise ValueError('Reading evidence scope changed')
        keys = {'page_image', 'native_text'} if side == 'source' else {'page_image', 'structured_blocks'}
        for entry in files:
            if set(entry.get('file_hashes', {})) != keys:
                raise ValueError('Reading material requires per-file hashes')
            for key in keys:
                file = Path(entry[key])
                file = file if file.is_absolute() else path.parent/file
                if sha(file.read_bytes()) != entry['file_hashes'][key]:
                    raise ValueError('Reading material changed: ' + str(file))
    return bindings


def validate_reading_bundle(bundle_path, package=None):
    """Recompute metrics from all 80 paired answers and explicit human judgments."""
    bundle_path = Path(bundle_path)
    bundle = read(bundle_path)
    if bundle.get('schema') != 'paired-reading-evidence/1':
        raise ValueError('Unsupported paired reading evidence schema')
    root = bundle_path.parent
    suite, _ = _load(root, bundle.get('suite'))
    questions = validate_formal_suite(suite)
    if len(questions) != 80:
        raise ValueError('Formal reading needs all 80 frozen test questions')
    tasks, runs, answers, bindings = {}, {}, {}, {}
    for side in ('source', 'candidate'):
        tasks[side], task_path = _load(root, bundle.get(side + '_task'))
        bindings[side] = _task(tasks[side], task_path, side, suite, questions)
        run, _ = _load(root, bundle.get(side + '_run'))
        if (run.get('task_sha256') != bundle[side + '_task']['sha256'] or run.get('side') != side
                or run.get('status') != 'completed' or not run.get('reader') or not run.get('context_id')
                or not run.get('configuration_id') or run.get('gold_answers_seen') is not False
                or run.get('other_side_answers_seen') is not False):
            raise ValueError('Reading run requires a completed, isolated, answer-blind attestation')
        answers[side] = _indexed(run.get('answers'), questions, 'Actual reader answers')
        for answer in answers[side].values():
            if not isinstance(answer.get('answer'), str) or not answer['answer'].strip() or not isinstance(answer.get('citations'), list):
                raise ValueError('Actual answer text and explicit citations list required')
        runs[side] = run
    if bindings['source'] != bindings['candidate']:
        raise ValueError('Paired materials bind different documents')
    if (runs['source']['context_id'] == runs['candidate']['context_id']
            or runs['source']['configuration_id'] != runs['candidate']['configuration_id']):
        raise ValueError('Paired runs need separate contexts and the same reader configuration')
    if package is not None:
        from .workflow import package_hash
        manifest = read(Path(package)/'manifest.json'); did = manifest['document_id']
        if bindings['candidate'].get(did) != {'source_hash': manifest['source_hash'], 'package_hash': package_hash(package)}:
            raise ValueError('This document is not covered by current paired reading evidence')
        if not any(any(r['document_id'] == did for r in q['source_refs']) and q['category'] != 'abstention' for q in questions.values()):
            raise ValueError('This document has no answerable formal question')
    judgment, _ = _load(root, bundle.get('judgments'))
    if (judgment.get('reviewer_kind') != 'human' or not judgment.get('reviewer')
            or judgment.get('suite_questions_hash') != suite['questions_hash']
            or any(judgment.get(side + '_run_sha256') != bundle[side + '_run']['sha256'] for side in runs)):
        raise ValueError('Human judgments must bind the exact suite and paired answer runs')
    records = _indexed(judgment.get('questions'), questions, 'Human judgments')
    counts = {'total': len(questions), 'correct': 0, 'original_correct': 0,
              'core_total': 0, 'core_correct': 0, 'original_core_correct': 0,
              'critical_errors': 0, 'figure_regressions': 0, 'unsupported_citations': 0,
              'abstention_total': 0, 'abstention_correct': 0}
    for qid, q in questions.items():
        record = records[qid]
        if record.get('question_hash') != gold_question_hash(q) or not record.get('rationale'):
            raise ValueError('Judgment requires exact question binding and a rationale')
        for side in runs:
            result = record.get(side, {})
            if result.get('answer_hash') != sha(answers[side][qid]):
                raise ValueError('Judgment refers to a different reader answer')
            if any(type(result.get(k)) is not bool for k in ('correct', 'critical_error', 'citations_supported')):
                raise ValueError('Each side requires explicit correctness, critical error and citation decisions')
        if type(record.get('figure_regression')) is not bool:
            raise ValueError('Explicit figure regression judgment required')
        source, candidate = record['source'], record['candidate']
        counts['original_correct'] += source['correct']; counts['correct'] += candidate['correct']
        if q.get('critical') or q.get('retention_required'):
            counts['core_total'] += 1
            counts['core_correct'] += candidate['correct']; counts['original_core_correct'] += source['correct']
        counts['critical_errors'] += candidate['critical_error']
        counts['unsupported_citations'] += not candidate['citations_supported']
        counts['figure_regressions'] += record['figure_regression'] or (q['category'] == 'chart' and source['correct'] and not candidate['correct'])
        if q['category'] == 'abstention':
            counts['abstention_total'] += 1; counts['abstention_correct'] += candidate['correct']
    failures = []
    if counts['correct']/counts['total'] < .95: failures.append('overall_accuracy_below_95_percent')
    if not counts['core_total'] or counts['core_correct']/counts['core_total'] < .95: failures.append('core_accuracy_below_95_percent')
    if counts['correct'] < counts['original_correct'] or counts['core_correct'] < counts['original_core_correct']: failures.append('worse_than_original')
    for key in ('critical_errors', 'figure_regressions', 'unsupported_citations'):
        if counts[key]: failures.append(key)
    if counts['abstention_correct'] != counts['abstention_total']: failures.append('abstention_failed')
    return {**counts, 'passed': not failures, 'failures': failures,
            'scope': 'paired evidence reading; not RAG or complete figure annotation',
            'identity_limit': 'Reader isolation and human identity are attested, not independently authenticated',
            'bundle_sha256': sha(bundle_path.read_bytes()), 'suite_questions_hash': suite['questions_hash']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle'); parser.add_argument('--package'); parser.add_argument('--output')
    args = parser.parse_args()
    result = validate_reading_bundle(args.bundle, args.package)
    if args.output:
        if Path(args.output).exists(): raise ValueError('Do not overwrite previous assessment')
        write(args.output, result)
    print(result)
