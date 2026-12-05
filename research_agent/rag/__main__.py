import argparse,json
from pathlib import Path
from ..knowledge.store import read

def main():
    p=argparse.ArgumentParser(description='Typed investment RAG with dialogue-GPT task import')
    sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('index');b.add_argument('database');b.add_argument('packages',nargs='+');b.add_argument('--metadata');b.add_argument('--model-cache');b.add_argument('--lexical-only',action='store_true');b.add_argument('--experimental',action='store_true')
    b.add_argument('--grounded-regions',action='store_true',help='Index source-backed table rows and complete figures alongside the original evidence.')
    s=sub.add_parser('search');s.add_argument('database');s.add_argument('query');s.add_argument('--filters');s.add_argument('--principal',default='local-owner');s.add_argument('--mode',choices=['lexical','vector','hybrid'],default='lexical');s.add_argument('--model-cache');s.add_argument('--rerank',action='store_true');s.add_argument('--experimental-rerank',action='store_true')
    s.add_argument('--experimental-units',action='store_true')
    s.add_argument('--evidence-completion',action='store_true')
    s.add_argument('--typed-delivery',action='store_true')
    s.add_argument('--evidence-type',choices=['visual','text'])
    r=sub.add_parser('start');r.add_argument('folder');r.add_argument('database');r.add_argument('question');r.add_argument('--principal',default='local-owner');r.add_argument('--filters');r.add_argument('--mode',choices=['lexical','vector','hybrid'],default='lexical');r.add_argument('--model-cache');r.add_argument('--rerank',action='store_true')
    r.add_argument('--experimental-units',action='store_true')
    r.add_argument('--evidence-completion',action='store_true')
    r.add_argument('--first-pass-planning',action='store_true')
    r.add_argument('--typed-delivery',action='store_true')
    q=sub.add_parser('share-vectors');q.add_argument('source');q.add_argument('target')
    for name in ('resume','pending'):
        q=sub.add_parser(name);q.add_argument('folder')
    q=sub.add_parser('import');q.add_argument('folder');q.add_argument('response')
    q=sub.add_parser('calculate');q.add_argument('request');q.add_argument('--principal',default='local-owner')
    q=sub.add_parser('freeze-evaluation');q.add_argument('source');q.add_argument('destination')
    q=sub.add_parser('evaluate');q.add_argument('database');q.add_argument('suite');q.add_argument('output');q.add_argument('--mode',choices=['lexical','vector','hybrid'],default='lexical');q.add_argument('--model-cache');q.add_argument('--rerank',action='store_true');q.add_argument('--repeats',type=int,default=3)
    q.add_argument('--evidence-completion',action='store_true')
    q.add_argument('--typed-delivery',action='store_true')
    args=p.parse_args();models=None
    if (args.command=='index' and not args.lexical_only) or (args.command in {'search','evaluate'} and (args.mode!='lexical' or args.rerank)):
        from ..knowledge.retrieval import LocalModels
        models=LocalModels(args.model_cache)
    if args.command=='index':
        from .index import build
        result=build(args.database,args.packages,read(args.metadata) if args.metadata else None,models,args.experimental,
                     contextual=args.grounded_regions,grounded_regions=args.grounded_regions)
    elif args.command=='search':
        from .search import search
        result=search(args.database,args.query,args.principal,read(args.filters) if args.filters else None,models=models,mode=args.mode,rerank=args.rerank,experimental_rerank=args.experimental_rerank,experimental_units=args.experimental_units,evidence_completion=args.evidence_completion,typed_delivery=args.typed_delivery,evidence_type=args.evidence_type)
    elif args.command=='share-vectors':
        from .shared_vectors import share_vectors
        result=share_vectors(args.source,args.target)
    elif args.command=='freeze-evaluation':
        from .evaluation import freeze
        result=freeze(read(args.source),args.destination)
    elif args.command=='evaluate':
        from .evaluation import evaluate
        result=evaluate(args.database,args.suite,args.output,models,args.mode,args.rerank,args.repeats,evidence_completion=args.evidence_completion,typed_delivery=args.typed_delivery)
    elif args.command=='calculate':
        from .calculations import calculate
        request=read(args.request);result=calculate(request['operation'],request['inputs'],args.principal)
    else:
        from .workflow import start,resume,import_result
        if args.command=='start':result=start(args.folder,args.database,args.question,args.principal,read(args.filters) if args.filters else None,args.mode,args.rerank,args.model_cache,experimental_units=args.experimental_units,evidence_completion=args.evidence_completion,first_pass_planning=args.first_pass_planning,typed_delivery=args.typed_delivery)
        elif args.command=='resume':result=resume(args.folder)
        elif args.command=='import':result=import_result(args.folder,args.response)
        else:
            from ..knowledge.store import sha
            pending=read(Path(args.folder)/'pending.json');task=read(pending['task_path'])
            # Envelope for the dialogue GPT result; fill context_id and result, then run `import`.
            result={**pending,'task_sha256':sha(task),'response_template':{'task_id':task['task_id'],'task_sha256':sha(task),
                    'actor':'GPT_dialogue','context_id':'<填写本次 GPT 对话的标识>','result':{}}}
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
