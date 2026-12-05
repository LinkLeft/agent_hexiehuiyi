import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.knowledge.store import write, read, sha
from research_agent.knowledge.benchmark_materials import prepare


class DiagnosticMaterialTests(unittest.TestCase):
    def fixture(self, root):
        q = {'id':'restricted-test', 'split':'test', 'question':'Restricted data?',
             'answer':'SECRET GOLD', 'query_context':{'principal':'outsider'},
             'source_refs':[{'document_id':'doc','source_hash':'source','page':1}]}
        write(root/'suite.json', {'questions':[q], 'questions_hash':sha([q]), 'frozen':False})
        write(root/'document/job.json', {'document_id':'doc', 'source_hash':'source'})
        write(root/'document/candidate/manifest.json', {'document_id':'doc'})
        write(root/'batch/batch.json', {'jobs':[str(root/'document/job.json')]})

    def test_standard_test_gate_unchanged(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);self.fixture(root)
            for split in ('test','all'):
                with self.assertRaises(ValueError):
                    prepare(root/'suite.json', root/'batch', root/split, split)
                self.assertFalse((root/split).exists())

    def test_diagnostic_does_not_expose_denied_evidence_or_gold(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);self.fixture(root)
            with patch('research_agent.knowledge.benchmark_materials.authorize',side_effect=PermissionError):
                result=prepare(root/'suite.json', root/'batch', root/'run','all',diagnostic=True)
            self.assertFalse(result['production_acceptance'])
            self.assertFalse(result['suite_frozen'])
            self.assertEqual(result['denied_questions'],['restricted-test'])
            for side in ('source','candidate'):
                path=root/'run'/side/'reader-task.json';task=read(path)
                self.assertNotIn('SECRET GOLD',path.read_text(encoding='utf-8'))
                self.assertEqual(task['evaluation_mode'],'diagnostic')
                self.assertEqual(task['questions'][0]['access_status'],'denied')
                self.assertEqual(task['questions'][0]['read_evidence'],[])
                self.assertIsNone(task['questions'][0]['answer'])
            self.assertFalse(read(root/'suite.json')['frozen'])


if __name__=='__main__':unittest.main()
