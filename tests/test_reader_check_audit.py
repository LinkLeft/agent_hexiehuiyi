import unittest
from research_agent.knowledge.reader_check_audit import quote_present

class ReaderQuoteAuditTests(unittest.TestCase):
    def test_normalized_literal_ellipsis_and_no_fabricated_quote(self):
        text='Capacity could become excess supply\nif funding weakens.'
        self.assertTrue(quote_present('could become … if funding weakens',text))
        self.assertFalse(quote_present('will become excess supply',text))
        self.assertFalse(quote_present('if funding weakens … could become',text))
        self.assertFalse(quote_present('...',text))

if __name__=='__main__':unittest.main()
