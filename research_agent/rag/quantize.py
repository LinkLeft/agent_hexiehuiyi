"""Create an experimental int8 index without changing documents or source text."""
from contextlib import closing
from pathlib import Path
import sqlite3
from ..knowledge.store import sha,write
from .vector_codec import quantize,FLOAT32,INT8


def quantize_index(source,target):
    source=Path(source).resolve();target=Path(target).resolve()
    if target.exists():raise ValueError('New experimental index version required')
    before=sha(source.read_bytes());target.parent.mkdir(parents=True,exist_ok=True)
    error=0;count=0;old_vector_bytes=0;new_vector_bytes=0
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as src,closing(sqlite3.connect(target)) as db:
        config=dict(src.execute('SELECT key,value FROM config'))
        if config.get('vector_codec',FLOAT32)!=FLOAT32 or config.get('vector_storage','inline/1')!='inline/1':raise ValueError('Quantization must start from original inline float32 vectors')
        src.backup(db)
        for key,vector in src.execute('SELECT id,vector FROM entries'):
            if vector is None:raise ValueError('All entries require original embedding vectors')
            compact,delta=quantize(vector)
            db.execute('UPDATE entries SET vector=? WHERE id=?',(compact,key))
            count+=1;old_vector_bytes+=len(vector);new_vector_bytes+=len(compact);error=max(error,delta)
        db.execute("INSERT OR REPLACE INTO config VALUES('vector_codec',?)",(INT8,))
        db.execute("INSERT OR REPLACE INTO config VALUES('vector_quality_gate','not_evaluated')")
        db.commit();db.execute('VACUUM')
        # Source data and contentless-FTS row associations must remain exact.
        for table,columns in [('docs','rowid,*'),('entries','rowid,id,doc,block,kind,text,provenance,requires_vision')]:
            left=src.execute(f'SELECT {columns} FROM {table} ORDER BY id')
            right=db.execute(f'SELECT {columns} FROM {table} ORDER BY id')
            while True:
                a=left.fetchmany(256);b=right.fetchmany(256)
                if a!=b:raise ValueError('Quantization changed source records or row associations')
                if not a:break
        for table in ['terms','ocr_terms']:db.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
        if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Invalid quantized index')
    if sha(source.read_bytes())!=before:raise ValueError('Original index changed during experiment')
    result={'schema':'vector-quantization-experiment/1','source':str(source),'target':str(target),
        'source_sha256':before,'target_sha256':sha(target.read_bytes()),'vector_codec':INT8,'vectors':count,
        'before_bytes':source.stat().st_size,'after_bytes':target.stat().st_size,
        'old_vector_bytes':old_vector_bytes,'new_vector_bytes':new_vector_bytes,'max_component_absolute_error':error,
        'source_records_identical':True,'lossless':False,
        'notice':'Only search vectors are approximate. Native text, metadata and source packages are unchanged. Rank/recall/answer effects require evaluation.',
        'production_acceptance':False,'quality_gate':'not_evaluated'}
    write(str(target)+'.quantization.json',result);return result
