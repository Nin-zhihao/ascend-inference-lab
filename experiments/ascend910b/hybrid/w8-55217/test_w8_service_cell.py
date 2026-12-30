import json,unittest
from w8_service_cell import consume,observed
class StreamTest(unittest.TestCase):
    def events(self,usage):
        vals=[{'choices':[{'index':0,'text':'','token_ids':[90],'prompt_token_ids':[3]}]},{'choices':[{'index':0,'text':'x','token_ids':[91,92],'finish_reason':'length'}]},{'choices':[],'usage':usage}];return [b'data: '+json.dumps(v).encode() for v in vals]+[b'data: [DONE]']
    def test_token_time_not_text_or_usage_time(self):
        s=consume(self.events(dict(prompt_tokens=1,completion_tokens=3)),{'start':0},[3],3,iter([1,3,8,9]).__next__);self.assertEqual((s['ttft'],s['tpot_ms'],s['received']),(1,1000,3))
    def test_reject_wrong_token_count(self):
        with self.assertRaises(ValueError):consume(self.events(dict(prompt_tokens=1,completion_tokens=2)),{'start':0},[3],3)
    def test_actual_batch_not_client_concurrency(self):
        obs=observed('Decode batch, #running-req: 4, mamba num: 4, npu graph: True, gen throughput (token/s): 20, #queue-req: 7');self.assertEqual(obs['decode_rows'],{4:1});self.assertEqual(obs['max_queue'],7)
if __name__=='__main__':unittest.main()
