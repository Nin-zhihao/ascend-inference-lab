"""口径回归：失败不能消失、usage/DONE不可算token、多token SSE不可算ITL。"""
import json
import unittest

from benchmark import percentile,read_sse,summarize


class MetricsTests(unittest.TestCase):
    def test_tail_interpolation(self):
        self.assertAlmostEqual(percentile([1,2,3,4],.95),3.85)

    def test_failed_request_still_extends_wall(self):
        good={'http_status':200,'sse_done':True,'error':None,'started':1,'ended':4,
              'first_content':2,'last_content':3,'usage':{'prompt_tokens':8,'completion_tokens':4}}
        bad={'http_status':500,'error':'failed','started':0,'ended':10}
        result=summarize([good,bad],8,4)
        self.assertEqual(result['output_tokens_s'],.4)
        self.assertEqual(result['failed'],1)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['metrics']['tpot_ms']['mean'],1000/3)

    def test_usage_mismatch_is_failure(self):
        row={'http_status':200,'sse_done':True,'error':None,'started':0,'ended':4,
             'first_content':1,'last_content':3,'usage':{'prompt_tokens':7,'completion_tokens':4}}
        self.assertEqual(summarize([row],8,4)['valid'],0)

    def test_sse_metadata_is_not_first_token(self):
        events=[{'choices':[]},{'choices':[{'text':'abc'}]},
                {'choices':[{'text':'def ghi'}]},
                {'choices':[],'usage':{'prompt_tokens':8,'completion_tokens':4}}]
        lines=[('data: '+json.dumps(e)+'\n').encode() for e in events]+[b'data: [DONE]\n']
        ticks=iter([1,2,4,5,6]); row={}
        read_sse(lines,row,clock=lambda:next(ticks))
        self.assertEqual(row['first_content'],2)
        self.assertEqual(row['last_content'],4)
        self.assertEqual(row['usage']['completion_tokens'],4)
        self.assertTrue(row['sse_done'])

    def test_missing_done_is_incomplete(self):
        row={}; read_sse([b'data: {"choices":[{"text":"a"}]}\n'],row,clock=lambda:1)
        self.assertFalse(row['sse_done'])


if __name__=='__main__':
    unittest.main()
