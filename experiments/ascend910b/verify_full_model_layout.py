"""Cross-check the on-device routed parameter inventory against E2 and target IDs."""
import argparse
import hashlib
import json
import pathlib


def read(path):
    return json.loads(path.read_bytes())


def check(root):
    observed=read(root/'e3-candidate-2-before.json')['results'][0]
    e2=read(root/'e2-single-layer-layout.json')
    rows=observed['layers'];runtimes=observed['runtimes']
    assert len(rows)==40 and len(runtimes)==1
    assert {row['name'] for row in rows}=={f'language_model.model.layers.{i}.mlp.experts.routed_experts' for i in range(40)}
    total_slots=0
    for row in rows:
        assert row['source_experts']==row['loaded_experts']==256 and row['slot_count']==128
        assert row['fields'].keys()==e2['fields'].keys()
        for name,field in row['fields'].items():
            single=e2['fields'][name]['single']
            assert field['shape'][1:]==single['shape'][1:]
            assert field['dtype']==single['dtype'] and field['format']==single['format']
            assert field['storage_bytes']==row['slot_count']*single['storage_bytes']
            assert field['device']=='npu:0'
            total_slots+=field['storage_bytes']
    assert runtimes[0]['host_bytes']==sum(row['host_bytes'] for row in rows)
    assert runtimes[0]['pinned_bytes']==sum(row['pinned_bytes'] for row in rows)
    b0=read(root/'e3-b0-original-before.json')['results'][0];b1=read(root/'e3-b1-disabled-before.json')['results'][0]
    assert b0==b1 and not b0['layers'] and not b0['runtimes']
    return {'passed':True,'target_layers':len(rows),'bytes':{'baseline_allocated':b0['allocated'],
        'candidate_allocated':observed['allocated'],'allocated_reduction':b0['allocated']-observed['allocated'],
        'host_expert_bytes':runtimes[0]['host_bytes'],'pinned_bytes':runtimes[0]['pinned_bytes'],
        'resident_expert_bytes':total_slots,'fallback_pool_bytes':runtimes[0]['fallback_bytes']},
        'disabled_allocations_exactly_match_baseline':True,'candidate_no_mtp_layers':True,
        'source_hashes':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
            'e3-candidate-2-before.json','e2-single-layer-layout.json','e3-b0-original-before.json','e3-b1-disabled-before.json')},
        'not_a_g2_peak_study':True}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=pathlib.Path);a=p.parse_args()
    r=check(a.root);(a.root/'e3-inventory-audit.json').write_text(json.dumps(r,indent=2),encoding='utf-8')
    print(json.dumps(r))
