import math
import struct
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.store import write,read,sha,put_blocks
from research_agent.rag.index import build
from research_agent.rag.quantize import quantize_index
from research_agent.rag.vector_codec import quantize,components,dot,INT8
from research_agent.rag.search import search


class FixtureModels:
    signature='synthetic-vector-codec-test'
    def chunks(self,text):return [text]
    def encode(self,texts,query=False):
        values=[]
        for text in texts:
            v=[.83,.13,.47] if 'revenue' in text else [-.31,.91,.17]
            norm=math.sqrt(sum(x*x for x in v));values.append([x/norm for x in v])
        return values


class VectorCodecTests(unittest.TestCase):
    def test_component_error_and_dot_product_bound(self):
        values=[math.sin(i*.13)/20 for i in range(384)];raw=struct.pack('<384f',*values)
        encoded,error=quantize(raw);scale,ints=components(encoded,INT8)
        original=struct.unpack('<384f',raw)
        self.assertLess(len(encoded),len(raw)/3)
        self.assertLessEqual(error,scale*.50001)
        query=[math.cos(i*.3)/20 for i in range(384)]
        expected=sum(x*y for x,y in zip(original,query))
        self.assertLessEqual(abs(dot(encoded,query,INT8)-expected),error*sum(abs(x) for x in query)+1e-12)
        self.assertEqual(dot(raw,query),expected)

    def test_zero_vector_and_invalid_payloads(self):
        blob,error=quantize(struct.pack('<3f',0,0,0))
        self.assertEqual(dot(blob,[1,2,3],INT8),0);self.assertEqual(error,0)
        for raw in [b'',b'abc',struct.pack('<f',float('nan')),struct.pack('<f',float('inf'))]:
            with self.assertRaises(ValueError):quantize(raw)
        for bad in [blob[:-1],b'bad'+blob[3:],blob+b'extra']:
            with self.assertRaises(ValueError):dot(bad,[1,2,3],INT8)
        with self.assertRaises(ValueError):dot(blob,[1],INT8)
        with self.assertRaises(ValueError):dot(blob,[1,2,3],'unknown')

    def test_index_preserves_sources_and_rejects_unapproved_default_use(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);packages=[]
            for did,principal in [('public','alice'),('private','bob')]:
                package=root/did
                blocks=[{'block_id':'a','page':1,'kind':'text','text':'revenue may rise 12.5%','bbox':[0,0,80,20]},
                        {'block_id':'b','page':1,'kind':'text','text':'risk may increase','bbox':[0,20,80,40]}]
                write(package/'manifest.json',{'document_id':did,'source_hash':did,'acl':[principal],
                    'pages':[{'page':1,'block_ids':['a','b'],'object':put_blocks(package,blocks)}]})
                packages.append(package)
            model=FixtureModels();source=root/'float.db';target=root/'int8.db'
            build(source,packages,models=model,experimental=True);original=sha(source.read_bytes())
            manifests=[sha((p/'manifest.json').read_bytes()) for p in packages]
            report=quantize_index(source,target)
            self.assertEqual(sha(source.read_bytes()),original)
            self.assertEqual([sha((p/'manifest.json').read_bytes()) for p in packages],manifests)
            self.assertTrue(report['source_records_identical']);self.assertFalse(report['lossless'])
            self.assertEqual(report['quality_gate'],'not_evaluated')
            with self.assertRaises(ValueError):search(target,'revenue','alice',models=model)
            with self.assertRaises(ValueError):quantize_index(target,root/'second.db')
            for mode in ['vector','hybrid','lexical']:
                a=search(source,'revenue','alice',models=model,mode=mode)
                b=search(target,'revenue','alice',models=model,mode=mode,experimental_vectors=True)
                self.assertEqual([x['evidence_id'] for x in a['recall_candidates']],[x['evidence_id'] for x in b['recall_candidates']])
                self.assertEqual(a['evidence'][0]['requested'],b['evidence'][0]['requested'])
                self.assertTrue(all(x['document_id']=='public' for x in b['recall_candidates']))
                if mode=='lexical':self.assertEqual(a['recall_candidates'],b['recall_candidates'])
            with closing(sqlite3.connect(target)) as db:
                db.execute("INSERT INTO config VALUES('vector_refinement','reencode_top60/1')")
                db.commit()
            refined=search(target,'revenue','alice',models=model,mode='vector',experimental_vectors=True)
            original_result=search(source,'revenue','alice',models=model,mode='vector')
            self.assertEqual([v['evidence_id'] for v in refined['recall_candidates']],
                             [v['evidence_id'] for v in original_result['recall_candidates']])
            self.assertEqual(refined['read_stats']['vectors_recomputed'],2)
            self.assertGreaterEqual(refined['read_stats']['vector_refinement_ms'],0)


if __name__=='__main__':unittest.main()
