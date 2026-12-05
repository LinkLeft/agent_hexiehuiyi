import unittest
from research_agent.knowledge.overprint import normalize_block, restore_text


class OverprintTests(unittest.TestCase):
    def atom(self,key,text,x=10,font='F'):
        return {'id':key,'text':text,'bbox':[x,10,x+30,30],'font':font,'size':18,'flags':4}

    def test_roundtrip_and_distinct_financial_values(self):
        atoms=[self.atom('a','-14'),self.atom('b','-14',10.5),self.atom('c','14'),
               self.atom('d','-14',80),self.atom('e','-14',10,font='Other')]
        b={'atom_ids':[a['id'] for a in atoms],'text':''.join(a['text']+' ' for a in atoms)}
        result=normalize_block(b,{a['id']:a for a in atoms})
        self.assertEqual(result['text'],'-14 14 -14 -14 ')
        self.assertEqual(restore_text(result),b['text'])
        self.assertEqual(len(result['text_expansions']),1)
        result['text']=result['text'].replace('-14','-13',1)
        with self.assertRaises(ValueError):restore_text(result)

    def test_anchor_does_not_drift_and_unknown_alignment_is_untouched(self):
        atoms=[self.atom(str(i),'9',10+i*.6) for i in range(4)]
        b={'atom_ids':[a['id'] for a in atoms],'text':''.join(a['text']+' ' for a in atoms)}
        result=normalize_block(b,{a['id']:a for a in atoms})
        self.assertEqual(result['text'],'9 9 ')
        self.assertEqual(restore_text(result),b['text'])
        b['text']='Edited 9 9'
        self.assertEqual(normalize_block(b,{a['id']:a for a in atoms}),b)


if __name__=='__main__':unittest.main()
