import tempfile
import unittest
from pathlib import Path

import fitz

from research_agent.knowledge.page_audit import compare


class PageAuditTests(unittest.TestCase):
    def test_full_page_detects_change_outside_chart(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/'source.pdf';same=root/'same.pdf';changed=root/'changed.pdf'
            for path,number in [(source,'100'),(same,'100'),(changed,'999')]:
                with fitz.open() as pdf:
                    p=pdf.new_page(width=300,height=400)
                    p.draw_rect(fitz.Rect(50,50,150,120),color=(0,0,1))
                    p.insert_text((50,300),'Revenue USD '+number)
                    pdf.save(path)
            exact=compare(source,same,root/'exact')
            self.assertTrue(exact['full_page_pixels_passed'])
            self.assertEqual(exact['pixel_exact_pages'],1)
            bad=compare(source,changed,root/'changed-audit')
            self.assertFalse(bad['full_page_pixels_passed'])
            self.assertEqual(bad['changed_pages'],['page-0001'])
            self.assertEqual(bad['other_page_differences']['text_hash'],[1])

    def test_geometry_failure_is_never_counted_as_pixel_verified(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name,width in [('source',300),('candidate',301)]:
                with fitz.open() as pdf:
                    pdf.new_page(width=width,height=400);pdf.save(root/(name+'.pdf'))
            result=compare(root/'source.pdf',root/'candidate.pdf',root/'audit')
            self.assertFalse(result['full_page_pixels_passed'])
            self.assertEqual(result['pixel_exact_pages'],0)
            self.assertEqual(result['unchecked_pages'],[1])


if __name__=='__main__':unittest.main()
