import copy,os,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from research_agent.knowledge.store import write,read,put_blocks,read_blocks,PageBlockReader,cross_page_owners
from research_agent.knowledge.retrieval import create_index,search_evidence

class LazyRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.package=self.root/'package';self.db=self.root/'index.db'
        self.blocks=[{'block_id':f'b{i}','kind':'text','page':i,'text':f'ordinary chapter {i}'} for i in range(1,31)]
        self.blocks[7]['text']='uniqueneedle earnings';self.save();create_index(self.db,[self.package],allow_candidates=True)
    def tearDown(self):self.tmp.cleanup()
    def save(self):
        pages=[]
        for i in range(1,31):
            rows=[b for b in self.blocks if b['page']==i]
            pages.append({'page':i,'object':put_blocks(self.package,rows),'block_ids':[b['block_id'] for b in rows]})
        write(self.package/'manifest.json',{'document_id':'d','acl':['alice'],'lifecycle':{'effective_date':'2026-11-25'},
            'pages':pages,'cross_page_owners':cross_page_owners(self.blocks)})
    def rebuild(self):
        self.db=self.root/'index2.db';self.save();create_index(self.db,[self.package],allow_candidates=True)
    def test_one_hit_reads_one_page_without_whole_package_hash(self):
        with patch('research_agent.knowledge.retrieval.package_hash',side_effect=AssertionError('whole package read')):
            result=search_evidence(self.db,'uniqueneedle','alice')
        self.assertEqual([h['block_id'] for h in result['evidence']],['b8'])
        self.assertEqual(result['read_stats']['page_objects_read'],1)
        self.assertEqual(result['read_stats']['index_text_rows_loaded'],1)
    def test_cross_page_table_note_context_and_cache(self):
        self.blocks.extend([
            {'block_id':'chart','kind':'table','page':8,'text':'','asset':{'path':'unused.png'},
             'member_ids':['chart','b8','b2'],'context_ids':['b12']},
            {'block_id':'second','kind':'text','page':8,'text':'uniqueneedle revenue'}])
        self.rebuild();result=search_evidence(self.db,'uniqueneedle','alice')
        first=next(h for h in result['evidence'] if h['block_id']=='b8')
        self.assertEqual({b['block_id'] for b in first['related']},{'chart','b2','b12'})
        self.assertEqual(result['read_stats']['page_objects_read'],3)
        self.assertGreater(result['read_stats']['page_cache_hits'],0)
        # Selecting the remote table member must find the owner on page 8.
        reader=PageBlockReader(self.package,'alice');self.assertEqual(reader.read(['b2'])[0]['visual_evidence_ids'],['chart'])
    def test_twenty_recall_metadata_only_eight_materialized(self):
        result=search_evidence(self.db,'ordinary','alice')
        self.assertEqual(len(result['recall_candidates']),20);self.assertEqual(len(result['evidence']),8)
        self.assertEqual(result['read_stats']['page_objects_read'],8)
    def test_no_cache_sharing_or_ocr_mutation(self):
        self.blocks.append({'block_id':'ocr','kind':'text','page':8,'text':'123 uncertain','extraction':'ocr_candidate'})
        self.rebuild();r=PageBlockReader(self.package,'alice')
        a=r.read(['ocr'])[0];a['ocr_candidate_text']='changed'
        self.assertEqual(r.read(['ocr'])[0]['ocr_candidate_text'],'123 uncertain');self.assertEqual(r.stats['page_objects_read'],1)
        with self.assertRaises(PermissionError):PageBlockReader(self.package,'bob')
    def test_revocation_version_change_and_selected_tampering_fail(self):
        manifest=read(self.package/'manifest.json');reader=PageBlockReader(self.package,'alice')
        manifest['acl']=[];write(self.package/'manifest.json',manifest)
        with self.assertRaises(PermissionError):reader.finish()
        with self.assertRaises(PermissionError):search_evidence(self.db,'uniqueneedle','alice')
        manifest['acl']=['alice'];write(self.package/'manifest.json',manifest)
        manifest['version']=2;write(self.package/'manifest.json',manifest)
        with self.assertRaises(ValueError):search_evidence(self.db,'uniqueneedle','alice')
    def test_same_stat_selected_object_still_has_crypto_integrity_check(self):
        p=self.package/read(self.package/'manifest.json')['pages'][7]['object']['path'];stat=p.stat()
        raw=bytearray(p.read_bytes());raw[-1]^=1;p.write_bytes(raw);os.utime(p,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'Corrupted block'):search_evidence(self.db,'uniqueneedle','alice')
    def test_legacy_index_keeps_full_hash_validation_but_lazy_reads(self):
        with sqlite3.connect(self.db) as db:
            db.execute('ALTER TABLE docs DROP COLUMN manifest_digest');db.execute('ALTER TABLE docs DROP COLUMN inventory_digest')
        db.close()
        result=search_evidence(self.db,'uniqueneedle','alice');self.assertEqual(result['read_stats']['page_objects_read'],1)
        (self.package/'extra').write_text('change')
        with self.assertRaises(ValueError):search_evidence(self.db,'uniqueneedle','alice')
    def test_hybrid_streaming_preserves_top_hit_and_only_expands_eight(self):
        class Model:
            signature='deterministic-test-only'
            def chunks(self,text):return [text]
            def encode(self,texts,query=False):
                return [[1.,0.] if query or 'uniqueneedle' in t else [0.,1.] for t in texts]
            def rerank(self,query,texts):return list(range(len(texts)))
        model=Model();db=self.root/'hybrid.db';create_index(db,[self.package],models=model,allow_candidates=True)
        result=search_evidence(db,'semanticquery','alice',models=model)
        self.assertEqual(result['evidence'][0]['block_id'],'b8')
        self.assertEqual(result['read_stats']['vector_rows_scanned'],30)
        self.assertEqual(result['read_stats']['page_objects_read'],8)
        self.assertEqual(len(result['recall_candidates']),20)
        reranked=search_evidence(db,'semanticquery','alice',models=model,use_reranker=True,allow_unvalidated_reranker=True)
        self.assertNotEqual(reranked['evidence'][0]['block_id'],'b8')
        self.assertEqual(reranked['read_stats']['page_objects_read'],8)
