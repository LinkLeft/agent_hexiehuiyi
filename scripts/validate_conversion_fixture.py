"""Integration fixture with known data, NOT a human/model review of real reports."""
import io
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fitz
from PIL import Image, ImageDraw, ImageFont
from research_agent.conversion.storage import read, write
from research_agent.conversion.manager import initialize, run_batch, pending
from research_agent.conversion.vision import import_response


def main():
    root=Path(__file__).resolve().parents[1]
    fixtures=root/'outputs'/'conversion-fixtures';fixtures.mkdir(parents=True,exist_ok=True)
    source=fixtures/'synthetic-charts-scan.pdf'
    if not source.exists():
        pdf=fitz.open()
        for kind, values, maximum in [('bar',[25,75],100),('line',[10,20,15],30)]:
            page=pdf.new_page(width=400,height=300)
            page.insert_text((35,30),'SYNTHETIC '+kind+' - not investment evidence',fontsize=12)
            page.draw_line((50,60),(50,220));page.draw_line((50,220),(350,220))
            page.insert_text((25,220),'0');page.insert_text((20,65),str(maximum))
            points=[]
            for i,value in enumerate(values):
                x=100+i*90;y=220-160*value/maximum
                if kind=='bar':page.draw_rect(fitz.Rect(x-15,y,x+15,220),color=(.1,.4,.7),fill=(.1,.4,.7))
                else:
                    page.draw_circle((x,y),3,color=(.1,.4,.7),fill=(.1,.4,.7))
                    if points:page.draw_line(points[-1],(x,y),color=(.1,.4,.7))
                    points.append((x,y))
                page.insert_text((x-8,y-8),str(value));page.insert_text((x-5,240),chr(65+i))
            page.insert_text((50,275),'Unit: USD. Source: synthetic fixture.')
        im=Image.new('RGB',(800,600),'white');draw=ImageDraw.Draw(im)
        font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',32)
        draw.multiline_text((50,60),'SYNTHETIC SCANNED PAGE\nRevenue: USD 100\nGrowth: -12.5%',font=font,fill='black',spacing=20)
        buffer=io.BytesIO();im.save(buffer,'PNG')
        page=pdf.new_page(width=400,height=300);page.insert_image(page.rect,stream=buffer.getvalue())
        pdf.save(source);pdf.close()
    manifest=fixtures/'manifest.json';write(manifest,{'downloads':[{'path':str(source),'pages':3,'name':'Synthetic chart and scan fixtures'}]})
    folder=initialize(root,manifest);job=read(folder/'batch.json')['documents'][0];docdir=Path(job['docdir'])
    meta=read(docdir/'document.json');meta['sample_pages']=[1,2,3];write(docdir/'document.json',meta)
    for _ in range(8):
        run_batch(folder)
        tasks=pending(folder)
        if not tasks:break
        for task in tasks:
            response=read(task['template']);response['reviewer']='AUTOMATED SYNTHETIC FIXTURE ORACLE'
            if task['role']=='analyze_layout':
                n=task['pages'][0];page=read(docdir/f'pages/{n:04d}.json')
                ident=f'p{n:04d}-fixture'
                block=dict(block_id=ident,kind='chart' if n<3 else 'text',role='figure' if n<3 else 'paragraph',
                    bbox=[0,0,400,300],atom_ids=[a['id'] for a in page['atoms']],
                    primitive_ids=[p['id'] for p in page['primitives']],related_ids=[])
                response.update(decision='revise',inspected_pages=[n],replacement_blocks=[block],reading_order=[ident])
                if n<3:
                    values=['25','75'] if n==1 else ['10','20','15']
                    response['patches']=[dict(block_id=ident,chart=dict(kind='bar' if n==1 else 'line',
                       title='Synthetic fixture',labels=list('ABC')[:len(values)],series=[dict(name='Value',values=values)],
                       unit='USD',axis_min='0',axis_max='100' if n==1 else '30',value_origin='native_labels',source_literals=values))]
                else:
                    response['patches']=[dict(block_id=ident,transcription='SYNTHETIC SCANNED PAGE\nRevenue: USD 100\nGrowth: -12.5%')]
                response['notes']='Known fixture data, not an automatic OCR/model result.'
            else:
                response.update(decision='needs_review',inspected_pages=[],notes='Integration fixture awaiting actual visual comparison; no human approval.')
            output=Path(task['template']).parent/'fixture-oracle.json';write(output,response);import_response(docdir,output)
    print(folder)


if __name__=='__main__':main()
