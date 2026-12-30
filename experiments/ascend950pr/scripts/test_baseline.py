import unittest
from unittest.mock import patch
from analyze import summarize,valid,repeats
from monitor import cards,metrics
from run_baseline import matrix,check
from hardware_collect import command_exists


class Tests(unittest.TestCase):
    def test_matrix(self):
        jobs=matrix()
        self.assertEqual(len(jobs),56)
        self.assertEqual(sum(j['n'] for j in jobs.values()),3104)
        self.assertEqual(jobs['H64']['length'],262144)
        self.assertEqual(len({j['seed'] for j in jobs.values()}),56)

    def test_stats(self):
        job=matrix()['A01']
        r=dict(kind='result',success=True,inputs=1024,outputs=1024,ttft=1,start=0,end=2.023,itl=[])
        bad=dict(r,outputs=1023,end=4)
        self.assertFalse(valid(bad,job))
        d=summarize([r,bad],[],job)
        self.assertAlmostEqual(d['user_tps'],1000)
        self.assertEqual(d['output_tps'],256)
        self.assertEqual(d['valid'],1)

    def test_safety(self):
        s=metrics('\n'.join('vllm:'+n+'{engine="0"} 0.0' for n in ['num_requests_running','num_requests_waiting','num_preemptions_total','request_success_total']))
        self.assertTrue(check(s,s,0))
        for k in s:
            with self.assertRaises(RuntimeError):
                check({**s,k:1},s,0)

    def test_cards(self):
        text='\n'.join(f'| {i} | Ascend950PR | OK | 215.8 57 0 / 0 |\n| | | 0000:E1:00.0 | 0 0 / 0 77846 / 86016 |' for i in range(4))
        self.assertEqual(cards(text)['0']['hbm'],77846)
        with self.assertRaises(RuntimeError):
            cards(text.replace('OK','Alarm'))

    def test_retest_neighbours(self):
        data={key:dict(case=key,status='PASSED',c=c,output_tps=t) for key,c,t in
              [('A01',1,100),('A02',2,110),('A04',4,105),('A08',8,103)]}
        with patch('analyze.results',return_value=data):
            self.assertEqual(len(repeats(None,None)),9)
            for i,t in enumerate([110,130,90],1):
                data[f'A02-r{i}']=dict(status='PASSED',output_tps=t)
            self.assertEqual(len(repeats(None,None)),11)

    def test_timeout_and_missing_usage(self):
        job=matrix()['A01']
        event=dict(kind='result',start=1,end=1801,error='timeout')
        self.assertFalse(valid(event,job))
        self.assertFalse(valid(dict(event,error='',success=True),job))
        self.assertNotIn('output_tps',summarize([event],[],job))

    def test_resume_ignores_completed(self):
        import argparse
        from run_baseline import select
        order=select(argparse.Namespace(case=None,stage=None),matrix())
        self.assertEqual(len(set(order)),len(order))
        self.assertEqual(order[:6],['A01','A02','D01','E01','G01','H01'])
        self.assertEqual(order[6],'A04')

    def test_hardware_config(self):
        import json
        from pathlib import Path
        cfg=json.loads((Path(__file__).resolve().parents[1]/'configs/hardware.json').read_text())
        self.assertEqual(cfg['cpu_allowed'],'0-7,12-31')
        self.assertEqual(len(cfg['inference_cases']),6)


if __name__=='__main__':
    unittest.main()
