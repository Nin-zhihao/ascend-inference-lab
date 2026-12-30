"""Compact read-only progress from completed samples; never infer pass from counts."""
import json
import pathlib

root=pathlib.Path('/home/armuser/strata-910b-poc-20261116/evidence')
completed={'b0':{'text':0,'image':0},'candidate':{'text':0,'image':0}}
bad=[];top1=steps=traces=0;max_abs=0.;exact=0;paired_mm={'raw_equal':0,'unwrapped_equal':0,'exact_generation':0}
for mode in completed:
    for kind in completed[mode]:
        for path in sorted(root.glob('e3-logits-g1-'+mode+'-'+kind+'-*/sample.json')):
            completed[mode][kind]+=1
            if mode!='candidate':continue
            if kind=='image':
                candidate=json.loads(path.read_bytes())
                base_path=path.parent.parent/(path.parent.name.replace('-candidate-','-b0-'))/'sample.json'
                baseline=json.loads(base_path.read_bytes())
                paired_mm['raw_equal']+=baseline['raw_protocol']==candidate['raw_protocol']
                paired_mm['unwrapped_equal']+=baseline['unwrapped_protocol']==candidate['unwrapped_protocol']
                paired_mm['exact_generation']+=baseline['free_response']['choices'][0]['message']['content']==candidate['free_response']['choices'][0]['message']['content']
            obj=json.loads((path.parent/'observed.json').read_bytes())
            for comp in obj['comparisons']:
                steps+=1;top1+=comp['top1_equal'];max_abs=max(max_abs,comp['max_abs']);exact+=comp['max_abs']==0
                if not comp['allclose'] or not comp['finite']:bad.append(path.parent.name)
            traces+=len(obj['layers'])
            for comp in obj['layers']:
                if not comp['allclose'] or not comp['finite']:bad.append(path.parent.name+'#layer')
print(json.dumps({'completed':completed,'steps':steps,'top1_matches':top1,'exact_steps':exact,
                  'max_abs':max_abs,'layer_checks':traces,'image_pairs':paired_mm,'failed_samples':sorted(set(bad))}))
