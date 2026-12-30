"""Insert a diagnostic callback after the native runner returns, outside graph capture."""
import hashlib,sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:]);raw=src.read_bytes();assert hashlib.sha256(raw).hexdigest()=='49e4fb2aadc66cd67b09adbb74d3ccdaf93496ac7e7539f1cfdfa228c6a608e7';s=raw.decode();line='            logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph\n            batch_result = GenerationBatchResult(';assert s.count(line)==1;s=s.replace(line,line.replace('            batch_result', '            from g2_graph_observer import after_runner\n            after_runner(self.model_runner,forward_batch,logits_output,bool(can_run_cuda_graph))\n            batch_result'));dst.write_text(s)
