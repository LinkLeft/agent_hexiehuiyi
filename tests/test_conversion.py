import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from PIL import Image, ImageDraw
from research_agent.conversion.storage import read, write, digest, byte_size
from research_agent.conversion.extract import extract_page, coverage, fallback_page
from research_agent.conversion.vision import import_response, apply_layout
from research_agent.conversion.manager import initialize, run_batch, pending, review, rebuild
from research_agent.conversion.render import validate_chart, chart_svg, table_html, sanitize_svg
from research_agent.conversion.evaluate import Fragment


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def pdf(self, scanned=False, rotated=False):
        path = self.root/'source.pdf'
        pdf = fitz.open(); page = pdf.new_page(width=300, height=400)
        if scanned:
            im = Image.new('RGB', (600, 800), 'white')
            ImageDraw.Draw(im).text((30, 30), 'Scanned financial table: -12.5%', fill='black')
            buf = io.BytesIO(); im.save(buf, 'PNG')
            page.insert_image(page.rect, stream=buf.getvalue())
        else:
            page.insert_text((25, 45), 'Revenue: -12.5% USD 100', fontsize=12)
            page.insert_text((25, 75), '<script>literal text</script>', fontsize=10)
        if rotated: page.set_rotation(90)
        pdf.save(path); pdf.close()
        return path

    def test_native_scanned_rotation_and_coverage(self):
        for scanned, rotated in ((False, True), (True, False)):
            path = self.pdf(scanned, rotated)
            folder = self.root/str(scanned); folder.mkdir()
            page = extract_page(path, folder, 1, digest(path.read_bytes()))
            self.assertEqual(coverage(page), [])
            self.assertEqual(page['original_rotation'], 90 if rotated else 0)
            if scanned:
                self.assertTrue(any(b['kind'] != 'text' for b in page['blocks']))
            else:
                broken = copy.deepcopy(page)
                broken['blocks'][0]['bbox'] = [1, 1, 2, 2]
                self.assertTrue(coverage(broken))
                self.assertEqual(coverage(fallback_page(broken)), [])
                broken = copy.deepcopy(page)
                broken['blocks'][1]['atom_ids'] += broken['blocks'][0]['atom_ids']
                self.assertTrue(any(p['code'] == 'text_ownership' for p in coverage(broken)))
            path.unlink()

    def test_exact_chart_and_security(self):
        chart = dict(kind='bar', title='Revenue', labels=['A','B'],
                     series=[dict(name='USD', values=['-12.5','100'])], unit='USD',
                     axis_min='-20', axis_max='120', value_origin='native_labels',
                     source_literals=['-12.5','100'])
        value = validate_chart(chart, {'text':'A -12.5 B 100'})
        self.assertIn('<rect', chart_svg(value))
        for update in ({'value_origin':'pixel_estimate'}, {'axis_scale':'log'},
                       {'source_literals':['100']}, {'axis_max':'NaN'}):
            with self.assertRaises(ValueError): validate_chart({**chart, **update}, {'text':'-12.5 100'})
        with self.assertRaises(ValueError):
            validate_chart({**chart, 'value_origin':'visible_labels'}, {'text':''})
        for bad in ('<svg><script>bad()</script></svg>', '<svg><image href="https://evil"/></svg>',
                    '<svg onload="bad()"/>', '<svg><path fill="url(https://evil)"/></svg>'):
            with self.assertRaises(ValueError): sanitize_svg(bad)
        parser = Fragment(); parser.feed('<img src="https://evil" onerror="bad()">')
        self.assertTrue(parser.errors)

    def test_table_spans_and_numbers(self):
        table = dict(rows=[['Metric','2026'],['Revenue','100']], source_literals=['2026','100'])
        self.assertIn('<table', table_html(table,'Metric 2026 Revenue 100'))
        with self.assertRaises(ValueError): table_html(table, 'Metric 2026 Revenue 101')
        with self.assertRaises(ValueError):
            table_html({**table, 'spans':[dict(row=0,column=0,rowspan=1,colspan=2)]}, '2026 100')

    def test_percent_raw_strings_and_merge_contract(self):
        chart=dict(kind='line',title='Growth',labels=['A','B'],series=[dict(name='Growth',values=['−12.5%','20%'])],
                   unit='%',axis_min='-20',axis_max='30',value_origin='native_labels',source_literals=['−12.5%','20%'])
        result=validate_chart(chart,{'text':'A −12.5% B 20%'})
        self.assertEqual(result.series[0].values[0],'−12.5%')
        self.assertIn('−12.5%',chart_svg(result))
        path=self.pdf();folder=self.root/'merge';folder.mkdir()
        page=extract_page(path,folder,1,digest(path.read_bytes()))
        replacement=dict(block_id='merged',kind='text',role='paragraph',bbox=[0,0,300,400],
                         atom_ids=[a['id'] for a in page['atoms']],primitive_ids=[],related_ids=[])
        response=dict(task_id='fixture',decision='revise',replacement_blocks=[replacement],patches=[],issues=[],reading_order=['merged'])
        merged=apply_layout(copy.deepcopy(page),response)
        self.assertEqual(coverage(merged),[])
        bad=copy.deepcopy(response);bad['replacement_blocks'][0]['atom_ids']=['unknown']
        with self.assertRaises(ValueError):apply_layout(page,bad)

    def test_interrupt_import_restart_and_human_gate(self):
        path = self.pdf()
        manifest = self.root/'manifest.json'
        write(manifest, {'downloads':[{'path':str(path),'pages':1,'name':'Synthetic fixture'},
                                      {'path':str(path),'pages':1,'name':'Duplicate'}]})
        folder = initialize(self.root, manifest)
        self.assertEqual(len(read(folder/'batch.json')['documents']), 1)
        with patch('research_agent.conversion.workflow.browser_checks', return_value={'passed':True,'pages':[],'errors':[]}):
            run_batch(folder)
            tasks = pending(folder); self.assertEqual(len(tasks),1)
            task = tasks[0]; docdir = Path(task['task']).parents[2]
            response = read(task['template']); response.update(reviewer='Automated test fixture',decision='pass',inspected_pages=[1])
            response_path = self.root/'response.json'
            write(response_path, {**response, 'source_hash':'wrong'})
            with self.assertRaises(ValueError): import_response(docdir, response_path)
            write(response_path, response)
            import_response(docdir,response_path); import_response(docdir,response_path)
            run_batch(folder)
            tasks = pending(folder); self.assertEqual(tasks[0]['role'],'review_conversion')
            response = read(tasks[0]['template']); response.update(reviewer='Automated test fixture',decision='pass')
            write(response_path,response)
            with self.assertRaises(ValueError): import_response(docdir,response_path)
            response['inspected_pages']=[1]; write(response_path,response);import_response(docdir,response_path)
            run_batch(folder)
            self.assertEqual(read(docdir/'status.json')['status'],'needs_review')
            with self.assertRaises(ValueError): review(folder,docdir.name,'approve','Test',False,'')
            before = digest(path.read_bytes())
            review(folder,docdir.name,'approve','AUTOMATED SYNTHETIC TEST ONLY',True,'Test fixture')
            self.assertEqual(read(docdir/'status.json')['status'],'completed')
            metric = read(docdir/'metrics.json')
            self.assertEqual(metric['replacement_bytes'],byte_size(docdir/'package'))
            self.assertEqual(metric['actual_cloud_reclaimed_bytes'],0)
            self.assertEqual(before,digest(path.read_bytes()))
            html = (docdir/'package/index.html').read_text(encoding='utf-8')
            self.assertNotIn('<script>',html)
            self.assertIn('&lt;script&gt;',html)
            run_batch(folder)
            self.assertEqual(read(docdir/'status.json')['status'],'completed')
            rebuild(folder,docdir.name)
            self.assertFalse((docdir/'human-review.json').exists())
            self.assertNotEqual(read(docdir/'status.json')['status'],'completed')
            self.assertTrue(list((docdir/'review-history').glob('*.json')))

    def test_crashed_block_resumes_without_rewriting_finished_block(self):
        from research_agent.conversion.render import process_block
        path=self.pdf();manifest=self.root/'crash.json'
        write(manifest,{'downloads':[{'path':str(path),'pages':1}]})
        folder=initialize(self.root,manifest)
        run_batch(folder);task=pending(folder)[0];docdir=Path(task['task']).parents[2]
        response=read(task['template']);response.update(reviewer='TEST ORACLE',decision='pass',inspected_pages=[1])
        response_path=self.root/'reply.json';write(response_path,response);import_response(docdir,response_path)
        def crash_one(state):
            if state['block_id'].endswith('b001'):raise RuntimeError('simulated worker crash')
            return process_block(state)
        with patch('research_agent.conversion.workflow.process_block',side_effect=crash_one):
            run_batch(folder)
        self.assertEqual(read(docdir/'status.json')['status'],'failed')
        existing=next((docdir/'results').glob('*.json'));mtime=existing.stat().st_mtime_ns
        with patch('research_agent.conversion.workflow.browser_checks',return_value={'passed':True,'pages':[],'errors':[]}):
            run_batch(folder)
        self.assertEqual(read(docdir/'status.json')['status'],'waiting_for_vision')
        self.assertEqual(existing.stat().st_mtime_ns,mtime)


if __name__ == '__main__': unittest.main()
