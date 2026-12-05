import tempfile
import unittest
from pathlib import Path
import fitz

from research_agent.knowledge.comparison import build
from research_agent.knowledge.store import put_object, put_blocks, read, write, sha
from research_agent.knowledge.workflow import package_hash


class ComparisonReviewTests(unittest.TestCase):
    def fixture(self, root):
        folder = root/'documents/fixture'; package = folder/'candidate'
        with fitz.open() as pdf:
            page = pdf.new_page(width=200,height=200)
            page.insert_text((10,40),'Source text 12.5%')
            page.draw_rect(fitz.Rect(10,60,150,160))
            raw = pdf.tobytes()
        source = root/'source.pdf'; source.write_bytes(raw)
        asset = put_object(package,raw,'.pdf'); regions = [{'page':1,'bbox':[0,0,200,200]}]
        blocks = [{'block_id':'figure','page':1,'kind':'image','bbox':[0,0,200,200],'text':'',
                   'regions':regions,'member_ids':['figure','text'],
                   'asset':{**asset,'format':'native_pdf_regions','regions':regions}},
                  {'block_id':'text','page':1,'kind':'text','bbox':[10,20,130,45],'text':'Source text 12.5%'}]
        obj = put_blocks(package,blocks)
        write(package/'manifest.json',{'document_id':'fixture','acl':['local-owner'],'figure_ids':['figure'],
                                      'pages':[{'page':1,'block_ids':['figure','text'],'object':obj}]})
        job = {'document_id':'fixture','folder':str(folder),'source_path':str(source),'source_hash':sha(raw),
               'title':'Fixture <script>never execute</script>', 'original_bytes':len(raw)}
        write(folder/'job.json',job); write(root/'batch.json',{'jobs':[str(folder/'job.json')]})
        write(folder/'review-task.json',{'task_id':'fixture-task','source_hash':sha(raw),
              'package_hash':package_hash(package),'required_checks':['figures_complete']})
        return folder

    def test_export_is_complete_hash_bound_and_does_not_approve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = self.fixture(root); before = package_hash(folder/'candidate')
            build(root)
            self.assertEqual(package_hash(folder/'candidate'),before)
            inventory = read(root/'review/review-inventory.json')
            self.assertEqual((inventory['pages'],inventory['blocks'],inventory['visual_regions']),(1,2,1))
            self.assertEqual(inventory['documents_accepted'],0)
            template = read(root/'review/fixture-review-template.json')
            self.assertEqual(template['reviewer'],''); self.assertIsNone(template['checks']['figures_complete'])
            self.assertFalse((folder/'accepted.json').exists())
            page = (root/'review/fixture.html').read_text(encoding='utf-8')
            self.assertIn('&lt;script&gt;',page); self.assertNotIn('<script>',page)
            self.assertIn('诊断展示',page); self.assertIn('page-1',page)

    def test_stale_task_or_modified_original_cannot_export_as_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); folder = self.fixture(root)
            path = folder/'review-task.json'; task = read(path); task['package_hash']='stale'; write(path,task)
            with self.assertRaisesRegex(ValueError,'not bound'): build(root)
            task['package_hash']=package_hash(folder/'candidate'); write(path,task)
            (root/'source.pdf').write_bytes(b'Changed source')
            with self.assertRaisesRegex(ValueError,'Source PDF changed'): build(root)

    def test_edited_template_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root); build(root)
            path = root/'review/fixture-review-template.json'; template = read(path)
            template['reviewer']='Actual reviewer draft'; write(path,template); before=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'overwrite edited review'): build(root)
            self.assertEqual(path.read_bytes(),before)


if __name__=='__main__': unittest.main()
