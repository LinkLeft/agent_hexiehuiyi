import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from research_agent.knowledge.store import put_blocks,write,sha
from research_agent.rag.index import build
from research_agent.rag.search import search
from research_agent.rag.shared_vectors import share_vectors


class Models:
    signature='shared-vector-test-fixture'
    def chunks(self,text):return [text]
    def encode(self,texts,query=False):
        return [[0.,0.,1.] if 'secret' in t else ([1.,0.,0.] if 'revenue' in t else [0.,1.,0.]) for t in texts]


class SharedVectorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);packages=[];self.models=Models()
        for did,acl in [('one',['alice']),('two',['alice']),('secret',['bob'])]:
            p=self.root/did
            texts=['revenue 12%','revenue may rise','risk conditions'] if did!='secret' else ['secretneedle']
            blocks=[{'block_id':str(i),'kind':'text','page':1,'bbox':[0,i*20,100,i*20+15],'text':s} for i,s in enumerate(texts)]
            write(p/'manifest.json',{'document_id':did,'title':did,'source_hash':did,'acl':acl,
                'pages':[{'page':1,'block_ids':[b['block_id'] for b in blocks],'object':put_blocks(p,blocks)}]})
            packages.append(p)
        self.source=self.root/'inline.db';self.shared=self.root/'shared.db'
        build(self.source,packages,models=self.models,experimental=True)
        self.report=share_vectors(self.source,self.shared)

    def tearDown(self):self.temp.cleanup()

    def test_exact_rank_scores_references_and_cache(self):
        self.assertTrue(self.report['all_source_rows_restored_exactly'])
        self.assertEqual(self.report['vector_references'],7);self.assertEqual(self.report['unique_vectors'],3)
        self.assertEqual(sha(self.source.read_bytes()),self.report['source_sha256'])
        for mode in ['lexical','vector','hybrid']:
            before=search(self.source,'revenue','alice',models=self.models,mode=mode)
            after=search(self.shared,'revenue','alice',models=self.models,mode=mode)
            for key in ['recall_candidates','expanded_evidence_ids','evidence','reason']:self.assertEqual(before[key],after[key])
            if mode!='lexical':
                self.assertEqual(after['read_stats']['vector_rows_scanned'],6)
                self.assertEqual(after['read_stats']['vector_score_computations'],2)
        with self.assertRaises(ValueError):share_vectors(self.source,self.shared)
        with self.assertRaises(ValueError):share_vectors(self.shared,self.root/'nested.db')

    def test_permissions_before_shared_vector_access_and_corruption_detection(self):
        with closing(sqlite3.connect(self.shared)) as db:
            private_id=db.execute("SELECT vector FROM entries WHERE doc='secret'").fetchone()[0]
            db.execute('UPDATE shared_vectors SET vector=? WHERE id=?',(b'corrupt',private_id));db.commit()
        # An inaccessible document's resource is not loaded by this principal.
        r=search(self.shared,'revenue','alice',models=self.models,mode='hybrid')
        self.assertTrue(r['evidence']);self.assertTrue(all(v['document_id']!='secret' for v in r['recall_candidates']))
        with self.assertRaises(ValueError):search(self.shared,'secretneedle','bob',models=self.models,mode='vector')
        self.assertEqual(search(self.shared,'secretneedle','outsider',models=self.models,mode='vector')['reason'],'no_authorized_evidence')

    def test_missing_pointer_does_not_silently_erase_candidates(self):
        with closing(sqlite3.connect(self.shared)) as db:
            db.execute("UPDATE entries SET vector=999 WHERE doc='one'");db.commit()
        with self.assertRaises(ValueError):search(self.shared,'revenue','alice',models=self.models,mode='vector')


if __name__=='__main__':unittest.main()
