import copy
import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.store import read, write, sha
from research_agent.knowledge.evaluation import COUNTS, DEV, gold_question_hash
from research_agent.knowledge.workflow import package_hash, validate_review
from research_agent.knowledge.reading_acceptance import validate_reading_bundle, validate_formal_suite


class ReadingAcceptanceTests(unittest.TestCase):
    """Synthetic control fixtures, never evidence that real reports passed."""
    def fixture(self, root):
        package = root/'document/candidate'
        write(package/'manifest.json', {'document_id': 'fixture', 'source_hash': 'source'})
        binding = {'fixture': {'source_hash': 'source', 'package_hash': package_hash(package)}}
        questions = []
        for category, count in COUNTS.items():
            for n in range(count):
                q = {'id': f'{category}-{n}', 'category': category, 'split': 'dev' if n < DEV[category] else 'test',
                     'status': 'verified', 'annotator': 'synthetic author', 'verified_against_original': True,
                     'question': 'Synthetic fixture?', 'answer': 'fixture', 'evidence': ['fixture:block'],
                     'retention_required': category != 'abstention', 'critical': category != 'abstention',
                     'source_refs': [{'document_id': 'fixture', 'source_hash': 'source', 'page': 1}],
                     'source_review': {'independent_human_verified': True}}
                q['independent_review'] = {'reviewer': 'synthetic reviewer', 'reviewer_kind': 'human', 'approved': True,
                                          'question_hash': gold_question_hash(q), 'response_hash': 'fixture',
                                          'mapping_package_hashes': {'fixture': binding['fixture']['package_hash']}}
                questions.append(q)
        suite = {'questions': questions, 'frozen': True, 'questions_hash': sha(questions), 'requires_independent_review': True}
        write(root/'suite.json', suite)
        selected = [q for q in questions if q['split'] == 'test']
        bundle = {'schema': 'paired-reading-evidence/1'}
        def bind(key, path):
            bundle[key] = {'path': path.name, 'sha256': sha(path.read_bytes())}
        bind('suite', root/'suite.json')
        answers = {}
        for side in ('source', 'candidate'):
            content = root/(side+'.txt'); content.write_text('Synthetic evidence', encoding='utf-8')
            keys = ('page_image', 'native_text') if side == 'source' else ('page_image', 'structured_blocks')
            task = {'side': side, 'split': 'test', 'suite_questions_hash': suite['questions_hash'],
                    'document_bindings': binding, 'questions': [
                        {'id': q['id'], 'question': q['question'], 'answer': None, 'access_status': 'authorized',
                         'read_evidence': [{'document_id': 'fixture', 'page': 1, **{k: str(content) for k in keys},
                                            'file_hashes': {k: sha(content.read_bytes()) for k in keys}}]} for q in selected]}
            write(root/(side+'-task.json'), task); bind(side+'_task', root/(side+'-task.json'))
            answers[side] = [{'id': q['id'], 'answer': 'Synthetic answer', 'citations': ['fixture:1']} for q in selected]
            write(root/(side+'-run.json'), {'side': side, 'task_sha256': bundle[side+'_task']['sha256'],
                  'status': 'completed', 'reader': 'synthetic test runner', 'context_id': side, 'configuration_id': 'fixture',
                  'gold_answers_seen': False, 'other_side_answers_seen': False, 'answers': answers[side]})
            bind(side+'_run', root/(side+'-run.json'))
        judgment = {'reviewer_kind': 'human', 'reviewer': 'synthetic fixture', 'suite_questions_hash': suite['questions_hash'],
                    **{side+'_run_sha256': bundle[side+'_run']['sha256'] for side in answers}, 'questions': []}
        for i, q in enumerate(selected):
            judgment['questions'].append({'id': q['id'], 'question_hash': gold_question_hash(q),
                 'rationale': 'Synthetic fixture only', 'figure_regression': False,
                 **{side: {'answer_hash': sha(answers[side][i]), 'correct': True, 'critical_error': False,
                           'citations_supported': True} for side in answers}})
        write(root/'judgments.json', judgment); bind('judgments', root/'judgments.json')
        write(root/'bundle.json', bundle)
        return package

    def rebind(self, root, key, file, value):
        write(root/file, value)
        bundle = read(root/'bundle.json'); bundle[key]['sha256'] = sha((root/file).read_bytes())
        write(root/'bundle.json', bundle)

    def test_all_pairs_required_and_metrics_recomputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package = self.fixture(root)
            result = validate_reading_bundle(root/'bundle.json', package)
            self.assertTrue(result['passed']); self.assertEqual(result['total'], 80)
            judgment = read(root/'judgments.json'); judgment['questions'].pop()
            self.rebind(root, 'judgments', 'judgments.json', judgment)
            with self.assertRaisesRegex(ValueError, 'every frozen test'): validate_reading_bundle(root/'bundle.json', package)

    def test_current_package_and_material_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package = self.fixture(root)
            (root/'candidate.txt').write_text('Altered evidence', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'material changed'): validate_reading_bundle(root/'bundle.json', package)
            package = self.fixture(root); (package/'new-file.txt').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'not covered'): validate_reading_bundle(root/'bundle.json', package)

    def test_high_score_cannot_hide_critical_error_or_chart_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package = self.fixture(root)
            original = read(root/'judgments.json')
            for field in ('critical_error', 'citations_supported'):
                judgment = copy.deepcopy(original)
                judgment['questions'][0]['candidate'][field] = field == 'critical_error'
                self.rebind(root, 'judgments', 'judgments.json', judgment)
                self.assertFalse(validate_reading_bundle(root/'bundle.json', package)['passed'])
            judgment = copy.deepcopy(original)
            chart = next(r for r in judgment['questions'] if r['id'].startswith('chart-'))
            chart['candidate']['correct'] = False
            self.rebind(root, 'judgments', 'judgments.json', judgment)
            result = validate_reading_bundle(root/'bundle.json', package)
            self.assertEqual(result['correct'], 79); self.assertEqual(result['figure_regressions'], 1)
            self.assertFalse(result['passed'])

    def test_modified_answer_even_with_rebound_run_needs_new_judgment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package = self.fixture(root)
            run = read(root/'candidate-run.json'); run['answers'][0]['answer'] = 'Different value'
            self.rebind(root, 'candidate_run', 'candidate-run.json', run)
            judgment = read(root/'judgments.json')
            judgment['candidate_run_sha256'] = sha((root/'candidate-run.json').read_bytes())
            self.rebind(root, 'judgments', 'judgments.json', judgment)
            with self.assertRaisesRegex(ValueError, 'different reader answer'): validate_reading_bundle(root/'bundle.json', package)

    def test_human_and_isolation_attestations_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package = self.fixture(root)
            judgment = read(root/'judgments.json'); judgment['reviewer_kind'] = 'model'
            self.rebind(root, 'judgments', 'judgments.json', judgment)
            with self.assertRaisesRegex(ValueError, 'Human judgments'): validate_reading_bundle(root/'bundle.json', package)
            self.fixture(root)
            run = read(root/'candidate-run.json'); run['context_id'] = 'source'
            self.rebind(root, 'candidate_run', 'candidate-run.json', run)
            with self.assertRaisesRegex(ValueError, 'separate contexts'): validate_reading_bundle(root/'bundle.json', package)

    def test_summary_only_document_review_cannot_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); package = self.fixture(root); folder = package.parent
            task = {'task_id': 'fixture', 'source_hash': 'source', 'package_hash': package_hash(package),
                    'required_checks': ['covered'], 'figure_ids': []}
            write(folder/'review-task.json', task); write(folder/'automatic-checks.json', {'issues': []})
            response = {**task, 'reviewer': 'synthetic', 'checks': {'covered': True}, 'reviewed_figures': [],
                        'ai_reading': {'total': 1, 'correct': 1, 'original_correct': 1, 'critical_errors': 0, 'figure_regressions': 0}}
            with self.assertRaisesRegex(ValueError, 'summary scores'): validate_review(folder, response)
            response['ai_reading'] = {'evidence_bundle': str(root/'bundle.json'), 'evidence_sha256': sha((root/'bundle.json').read_bytes())}
            validate_review(folder, response)

    def test_frozen_flag_cannot_replace_source_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            data = read(root/'suite.json'); original = copy.deepcopy(data)
            data['requires_independent_review'] = False
            with self.assertRaisesRegex(ValueError, 'independent source review'): validate_formal_suite(data)
            data = copy.deepcopy(original)
            data['questions'][0]['independent_review']['reviewer_kind'] = 'independent_model'
            data['questions_hash'] = sha(data['questions'])
            with self.assertRaisesRegex(ValueError, 'Human source review'): validate_formal_suite(data)
            data = copy.deepcopy(original); data['questions'][0]['answer'] = 'Changed gold'
            with self.assertRaisesRegex(ValueError, 'stale independent'): validate_formal_suite(data)


if __name__ == '__main__': unittest.main()
