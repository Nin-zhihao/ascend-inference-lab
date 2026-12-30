"""离线回放：历史统计口径、并发调度、流式失败、发布门禁。"""
from pathlib import Path
import io
import json
import unittest
from unittest.mock import patch
from matrix_client import order,retrieve
from matrix_stats import group_stats,overlap
from matrix_report import tables

ROOT=Path(__file__).resolve().parent


class MatrixTest(unittest.TestCase):
    def test_replay(self):
        for run,items in json.loads((ROOT/'joint-summary.json').read_text()).items():
            for length,old in items.items():
                cell=dict(arm=old['arm'],scenario='S3',sessions=12,first=4,follow=4,tokens=8576,output=int(length))
                g,queries,errors=group_stats(ROOT/'evidence'/run/length,cell)
                f=g['phases']['follow']
                self.assertEqual(f['source'],old['follow']['source'])
                self.assertAlmostEqual(g['total']/g['wall'],old['tok_s'])
                for field in ['ttft','tpot','e2e']:self.assertAlmostEqual(f[field],old['follow'][field])
                self.assertEqual(errors,old['errors'])

    def test_arrivals(self):
        for width in [4,8]:
            ids=order(24,True)
            self.assertEqual(ids[:4],[23,0,22,1]);self.assertEqual(sorted(ids),list(range(24)))
            self.assertEqual(len(ids[::width]),24//width)
        self.assertEqual(overlap([{'first':i,'last':i+2} for i in range(8)]),2)

    def test_stream(self):
        msg=b'data: {"id":"run1","choices":[{"token_ids":[13,14],"text":"123456"}]}\ndata: {"choices":[{"token_ids":[15],"text":"."}],"usage":{"prompt_tokens":2}}\n'
        job=({'key':'123456','id':1},'follow',[1,2],3)
        with patch('benchmark.call',return_value=io.BytesIO(msg+b'data: [DONE]\n')):
            self.assertTrue(retrieve(job)['correct'])
        with patch('benchmark.call',return_value=io.BytesIO(msg+b'data: [DONE]\n')):
            self.assertTrue(retrieve(({'key':'654321','id':1},'cold',[1,2],3))['correct'])
        with patch('benchmark.call',return_value=io.BytesIO(msg)):
            self.assertIn('failure',retrieve(job))

    def test_failed_read(self):
        cells=json.loads((ROOT/'configs/matrix.json').read_text())
        rows=[dict(c,run=c['id'],ttft=1,tpot=1,e2e=1,throughput=1,ttft_p95=1,e2e_p95=1,
                   data_sha='x',history_sha='a',target_seen=True,errors=[])
              for c in cells if c['stage']=='E3' and c['tokens']==65536 and c['follow']==8]
        bad=next(r for r in rows if r['arm']=='GMS')
        bad.update(read_errors=1,throughput=100)
        result=tables(rows)
        self.assertEqual(len(result['增量对照']),1)
        self.assertEqual(result['排除记录'][1][0],bad['run'])
        retry=dict(bad,read_errors=0,run='retry',throughput=1.5)
        self.assertEqual(tables(rows+[retry])['增量对照'][1][13],.5)
        with self.assertRaises(ValueError):tables(rows+[dict(retry,history_sha='b')])

    def test_publication(self):
        cells=json.loads((ROOT/'configs/matrix.json').read_text())
        rows=[dict(c,ttft=1,tpot=1,e2e=1,throughput=1,ttft_p95=1,e2e_p95=1,data_sha='x',target_seen=True)
              for c in cells if c['stage']=='E5' and c['tokens']==32768 and c['follow']==4]
        for row in rows:
            if row['arm']=='GMS':row.update(ttft=.8,quality_ok=True)
        self.assertEqual(len(tables(rows[:-1])['发布复核'])-1,6)
        result=tables(rows)['发布复核']
        self.assertEqual(sum(r[-1]=='稳定改善候选' for r in result),2)
        for row in rows:row['quality_ok']=False
        self.assertFalse(any(r[-1]=='稳定改善候选' for r in tables(rows)['发布复核']))


if __name__=='__main__':unittest.main()
