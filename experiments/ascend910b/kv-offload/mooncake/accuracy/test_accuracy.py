import json
import tempfile
import unittest
from pathlib import Path
from .audit import audit, namespace
from .compare import compare, evaluate, resolve, select_retries
from .runner import run
from .prepare import MANIFESTS, layout, load, validate
from .scoring import score


class TestAccuracy(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(len(layout('smoke')), 4)
        self.assertEqual(len(layout('lite')), 20)

    def test_scoring(self):
        row = {'task': 'qa_2', 'reference_answers': ['Paris']}
        self.assertEqual(score(row, 'The answer is Paris.'), 100.0)

    def test_audit(self):
        row = dict(path='ssd', cache_namespace='r', prompt_tokens=10, local_cache_hit=0,
                   external_kv_transfer=6, local_compute=4, ssd_ops=1, ssd_read_bytes=10,
                   load_errors=0, mapping_errors=0, cross_reads=0, request_id='x', batch_verified=True,
                   affinity_verified=True)
        self.assertEqual(audit(row, {'prompt_token_ids': [0] * 10}, 'ssd', 'r')[0], 'PASS')
        self.assertEqual(audit(row, {'prompt_token_ids': [0] * 10}, 'ssd', 'other')[0], 'INVALID')
        for change in [dict(external_kv_transfer=0,local_compute=10),dict(local_compute=3),dict(ssd_read_bytes=0)]:
            self.assertEqual(audit({**row,**change}, {'prompt_token_ids':[0]*10}, 'ssd','r')[0], 'INVALID')

    def test_manifest(self):
        rows = list(load(MANIFESTS,'lite').values())
        self.assertEqual(sum(x['mode']=='concurrent' for x in rows),16)
        rows[0].pop('words_sha256')
        with self.assertRaises(ValueError):
            validate('lite',rows)

    def test_difference(self):
        top = {f'token_id:{i}':-i for i in range(10)}
        a = dict(output_token_ids=[0,0],top_k=[top,top],score=100,finish_reason='stop')
        b = dict(a, output_token_ids=[0,8])
        self.assertEqual(evaluate(a,a,a)['status'],'PASS')
        self.assertEqual(evaluate(a,a,b)['status'],'WARN')
        self.assertEqual(compare(a,b)['first_difference'],2)
        self.assertFalse(compare(b,a)['bidirectional_top5'])
        self.assertEqual(evaluate(a,a,dict(b,score=0))['status'],'FAIL')

    def test_retry_cap(self):
        rows = [{'sample_id': str(i), 'status': 'WARN', 'comparison': {'first_difference': i, 'top10_overlap': 0}} for i in range(8)]
        self.assertEqual(len(select_retries(rows)), 4)

    def test_repeat(self):
        original = dict(status='WARN')
        failure = dict(status='FAIL',mode='serial')
        self.assertEqual(resolve(original,[failure]),'WARN')
        self.assertEqual(resolve(original,[failure,dict(failure,mode='concurrent')]),'FAIL')
        self.assertEqual(resolve(original,[dict(status='PASS')]),'FLAKY')
        self.assertNotEqual(namespace('a','control','x',0,'serial'),namespace('a','candidate','x',0,'serial'))

    def test_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            for profile, count in [('smoke',8),('lite',20)]:
                folder = Path(tmp)/profile
                self.assertEqual(run(folder,profile,dry=True)['status'],'INVALID')
                self.assertEqual(len(json.loads((folder/'metrics.json').read_bytes())),count)
                self.assertIn('INVALID',(folder/'report.md').read_text(encoding='utf8'))


if __name__ == '__main__':
    unittest.main()
