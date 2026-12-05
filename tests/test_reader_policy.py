import copy
import unittest
from research_agent.knowledge.reader_policy import VERSION,evidence_cues,validate_reader_checks

class ReaderPolicyTests(unittest.TestCase):
    def test_cues_preserve_source_and_do_not_invent_contradictions(self):
        blocks=[{'block_id':'a','page':1,'text':'Demand could fall if funding weakens.'},
                {'block_id':'b','page':1,'text':'Normalized value = (x-min)/(max-min).'},
                {'block_id':'c','page':2,'text':'Revenue in millions excluding discontinued operations.'}]
        before=copy.deepcopy(blocks);cues=evidence_cues(blocks)
        self.assertEqual(blocks,before)
        self.assertEqual([c['block_id'] for c in cues],['a','b','c'])
        self.assertIn('formula_or_scale',cues[1]['checks'])
        self.assertNotIn('source_conflict',str(cues))

    def fixture(self):
        return {'answer_draft':'Demand may fall.', 'evidence_checks':{'self_check_completed':True,
            'qualifiers':[{'source_ref':'doc:1:a','source_quote':'could fall','answer_phrase':'may fall','preserved':True}],
            'formula_consistency':{'applicable':False,'status':'not_applicable','source_refs':[],'explanation':''},
            'unit_check':{'status':'not_applicable','source_refs':[],'explanation':''}}}

    def test_unresolved_modality_and_empty_formula_proof_rejected(self):
        a=self.fixture();self.assertTrue(validate_reader_checks(a))
        a['evidence_checks']['qualifiers'][0]['preserved']=False
        with self.assertRaises(ValueError):validate_reader_checks(a)
        a=self.fixture();a['evidence_checks']['formula_consistency'].update(applicable=True,status='source_conflict')
        with self.assertRaises(ValueError):validate_reader_checks(a)

    def test_missing_draft_and_inconsistent_applicability_rejected(self):
        a=self.fixture();a['answer_draft']=''
        with self.assertRaises(ValueError):validate_reader_checks(a)
        a=self.fixture();a['evidence_checks']['formula_consistency']['applicable']=True
        with self.assertRaises(ValueError):validate_reader_checks(a)

    def test_inference_uncertainty_must_be_in_final_answer_not_checklist_only(self):
        a=self.fixture()
        a['answer']='The discrepancy is caused by rounding.'
        a['evidence_checks']['inferences']=[{'final_phrase':a['answer'], 'support':'hypothesis',
            'source_refs':['doc:1:a'],'limitation_phrase':'The source does not establish its cause.'}]
        with self.assertRaises(ValueError):validate_reader_checks(a,VERSION)
        a['answer']='Rounding may explain the discrepancy. The source does not establish its cause.'
        a['evidence_checks']['inferences'][0]['final_phrase']='Rounding may explain the discrepancy.'
        self.assertTrue(validate_reader_checks(a,VERSION))
        a['answer']='Rounding may explain the discrepancy.'
        with self.assertRaises(ValueError):validate_reader_checks(a,VERSION)

    def test_tentative_evidence_cue_and_explicit_empty_inference_contract(self):
        cues=evidence_cues([{'block_id':'new','page':1,'text':'This suggests orders could soften.'}])
        self.assertIn('qualifier_or_condition',cues[0]['checks'])
        a=self.fixture()
        with self.assertRaises(ValueError):validate_reader_checks(a,VERSION)
        a['evidence_checks']['inferences']=[]
        self.assertTrue(validate_reader_checks(a,VERSION))

    def test_declared_can_to_will_is_flagged_despite_preserved_checkbox(self):
        a=self.fixture();a['evidence_checks']['inferences']=[]
        a['evidence_checks']['qualifiers']=[{'source_ref':'doc:1:a','source_quote':'Delivery dates can vary.',
            'answer_phrase':'交付日期会改变','preserved':True}]
        with self.assertRaisesRegex(ValueError,'tentative-to-certain'):validate_reader_checks(a,VERSION)
        a['evidence_checks']['qualifiers'][0]['answer_phrase']='交付日期可能会改变'
        self.assertTrue(validate_reader_checks(a,VERSION))

if __name__=='__main__':unittest.main()
