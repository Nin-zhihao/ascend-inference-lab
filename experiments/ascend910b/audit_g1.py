"""Fail closed on missing samples, mismatched teacher inputs, or missed G1 thresholds."""
import argparse
import hashlib
import json
import pathlib


def read(path):
    return json.loads(path.read_bytes())


def audit(root):
    manifest=root/'g1-frozen.json'
    checksum=hashlib.sha256(manifest.read_bytes()).hexdigest()
    frozen=read(manifest)
    counts={'text':len(frozen['text']),'image':len(frozen['image'])}
    assert counts['text']>=200 and counts['image']>=100
    flags={mode:{field:0 for field in ('raw_protocol','unwrapped_protocol','raw_positive','unwrapped_positive')}
           for mode in ('b0','candidate')}
    steps=correct=0
    failures=[];layer_failures=[];missing=[];by_sample=[];max_abs=0.;worst=None;layer_checks=0
    for kind in ('text','image'):
        for spec in frozen[kind]:
            name=spec['name'];a=root/('e3-logits-g1-b0-'+name);b=root/('e3-logits-g1-candidate-'+name)
            if not all((path/'sample.json').exists() for path in (a,b)):
                missing.append(name);continue
            x,y=read(a/'observed.json'),read(b/'observed.json')
            xres,yres=read(a/'sample.json'),read(b/'sample.json')
            contract={'input_set_sha256':checksum,'sample':name,'modality':kind}
            assert x['sample_contract']==y['sample_contract']==contract and x['argmax']==y['forced_ids']
            assert xres['input_set_sha256']==yres['input_set_sha256']==checksum and xres['spec']==yres['spec']==spec
            assert all(xres['usage'][key]==yres['usage'][key] for key in ('prompt_tokens','completion_tokens','total_tokens'))
            assert len(x['argmax'])==len(y['argmax'])==len(y['comparisons'])==spec['steps']==32
            if spec['layer_trace']:
                trace_b=root/('e3-logits-g1-candidate-trace-'+name)/'observed.json'
                trace_a=root/('e3-logits-g1-b0-trace-'+name)/'observed.json'
                traced=y if not trace_b.exists() else read(trace_b)
                if trace_b.exists():assert read(trace_a)['argmax']==traced['forced_ids'] and traced['sample_contract']==contract
                if len({entry['layer'] for entry in traced['layers']})!=40:
                    missing.append(name+'#layer-trace')
                layer_checks+=len(traced['layers'])
                for entry in traced['layers']:
                    if not entry['allclose'] or not entry['finite']:
                        layer_failures.append({'sample':name,**entry})
            pair={'sample':name,'modality':kind,'steps':32,'top1_matches':0,'exact_steps':0,'max_abs':0.}
            for row in y['comparisons']:
                steps+=1;correct+=row['top1_equal'];pair['top1_matches']+=row['top1_equal']
                pair['max_abs']=max(pair['max_abs'],row['max_abs'])
                pair['exact_steps']+=row['max_abs']==0
                if row['max_abs']>max_abs:max_abs=row['max_abs'];worst=(name,row['step'])
                if not row['allclose'] or not row['finite']:
                    failures.append({'sample':name,**row})
            if kind=='image':
                for mode,res in [('b0',xres),('candidate',yres)]:
                    for mark,entry in [('raw',res['raw_protocol']),('unwrapped',res['unwrapped_protocol'])]:
                        flags[mode][mark+'_protocol']+=entry['pass']
                        flags[mode][mark+'_positive']+=entry['positive']
            by_sample.append(pair)
    fractions={mode:{key:count/counts['image'] for key,count in items.items()} for mode,items in flags.items()}
    drop={key:fractions['b0'][key]-fractions['candidate'][key] for key in ('raw_protocol','unwrapped_protocol')}
    top1=correct/steps if steps else None
    passed=not missing and not failures and not layer_failures and top1 is not None and top1>=.999 and all(value<=.0100000001 for value in drop.values())
    return {'status':'PASS' if passed else 'NOT_RUN' if missing else 'FAIL','input_set_sha256':checksum,'counts':counts,
            'successful_pairs':len(by_sample),'missing':missing,'logit_steps':steps,'top1_match_rate':top1,
            'max_abs_error':max_abs,'worst_location':worst,'out_of_tolerance':failures,'layer_checks':layer_checks,'layer_failures':layer_failures,
            'protocol_counts':flags,'protocol_fractions':fractions,'protocol_drop':drop,'by_sample':by_sample}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=pathlib.Path);p.add_argument('out',type=pathlib.Path)
    a=p.parse_args();result=audit(a.root)
    assert not a.out.exists()
    a.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('missing','by_sample','out_of_tolerance','layer_failures')}))
    raise SystemExit(0 if result['status']=='PASS' else 1)
