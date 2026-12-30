from ais_bench.benchmark.datasets import CustomDataset
from ais_bench.benchmark.models import VLLMCustomAPI
from ais_bench.benchmark.openicl.icl_evaluator import AccEvaluator
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.openicl.icl_prompt_template import PromptTemplate
from ais_bench.benchmark.openicl.icl_retriever import ZeroRetriever

models = [dict(type=VLLMCustomAPI, attr='service', abbr="C", model='Qwen4-35B-A3B', path='/home/labuser/.cache/modelscope/models/Eco-Tech--Qwen4-35B-A3B-w4a8/snapshots/master/tokenizer-compat',
               stream=True, request_rate=0, use_timestamp=False, retry=1, host_ip='127.0.0.1',
               host_port=18440, max_out_len=1024, batch_size=1,
               generation_kwargs=dict(temperature=0, ignore_eos=True, add_special_tokens=False))]
datasets = [dict(type=CustomDataset, abbr='input-'+"1024", path="/home/labuser/qwen4-graph-mtp-aisbench/datasets/1024.jsonl",
                 reader_cfg=dict(input_columns=['question','max_out_len'], output_column='answer'),
                 infer_cfg=dict(prompt_template=dict(type=PromptTemplate,template='{question}'),
                                retriever=dict(type=ZeroRetriever),inferencer=dict(type=GenInferencer)),
                 eval_cfg=dict(evaluator=dict(type=AccEvaluator)))]
from ais_bench.benchmark.summarizers import DefaultPerfSummarizer
from ais_bench.benchmark.calculators import DefaultPerfMetricCalculator

summarizer = dict(
    attr = "performance",
    type=DefaultPerfSummarizer,
    calculator=dict(
        type=DefaultPerfMetricCalculator,
        stats_list=["Average", "Min", "Max", "Median", "P75", "P90", "P99"],
    )
)