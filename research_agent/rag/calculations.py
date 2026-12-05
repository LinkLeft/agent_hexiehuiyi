"""Auditable decimal arithmetic over explicitly quoted values, no eval/LLM math."""
from decimal import Decimal
import re
from ..knowledge.evidence_binding import validate_binding
from ..knowledge.store import sha

def calculate(operation,inputs,principal='local-owner'):
    if operation not in {'add','subtract','multiply','divide','percent_change','percentage_point_change','compound_success_percent'}:
        raise ValueError('Unsupported arithmetic operation')
    if len(inputs)!=2:raise ValueError('Two explicitly sourced operands required')
    values=[];proofs=[]
    for item in inputs:
        validate_binding(item['package'],item['binding'],principal)
        raw=item['value_raw']
        if not isinstance(raw,str) or not re.fullmatch(r'[+-]?\d+(?:\.\d+)?',raw):raise ValueError('Unambiguous decimal strings required')
        # Token boundaries stop 14 from being justified by a quote saying 140.
        if not re.search(r'(?<![\d.,+\-−])'+re.escape(raw)+r'(?![\d.,])',item['binding']['quote']):raise ValueError('Operand absent from exact source quote')
        for key in ('entity','metric','period','unit','basis'):
            if not isinstance(item.get(key),str) or not item[key].strip():raise ValueError('Operand semantics must be explicit')
        values.append(Decimal(raw));proofs.append({k:v for k,v in item.items() if k!='package'})
    a,b=values
    if operation in {'add','subtract','percent_change','percentage_point_change'} and inputs[0]['unit']!=inputs[1]['unit']:
        raise ValueError('Unit mismatch; explicit conversion required')
    if operation=='add':result=a+b
    elif operation=='subtract':result=a-b
    elif operation=='multiply':result=a*b
    elif operation=='divide':
        if b==0:raise ValueError('Division by zero')
        result=a/b
    elif operation=='percent_change':
        if b==0:raise ValueError('Zero comparison base')
        result=(a/b-1)*100
    elif operation=='compound_success_percent':
        if inputs[0]['unit']!='%' or inputs[1]['unit']!='steps' or not 0<=a<=100 or b!=b.to_integral_value() or not 1<=b<=10000:
            raise ValueError('Compound success requires 0..100 percent and 1..10000 integer steps')
        result=(a/100)**int(b)*100
    else:
        if inputs[0]['unit']!='%':raise ValueError('Percentage point change requires percent operands')
        result=a-b
    output={'operation':operation,'inputs':proofs,'value':str(result),'semantic_compatibility':'requires_source_review',
            'note':'Arithmetic does not prove periods, accounting bases or entities are comparable. No implicit units or missing multipliers.'}
    output['calculation_id']='calc_'+sha(output);return output
