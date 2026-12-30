"""Run allocation-free configuration checks without importing a GPU stack."""
import importlib.util
import pathlib
import sys
import unittest
from types import SimpleNamespace as NS

path=pathlib.Path(__file__).resolve().parents[2]/'references/vllm-ascend-v030/vllm_ascend/expert_offload/config.py'
spec=importlib.util.spec_from_file_location('offload_config_under_test',path)
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
Config=module.RoutedExpertOffloadConfig


def valid():
    return NS(model_config=NS(enforce_eager=True,quantization='ascend',dtype='torch.bfloat16',is_moe=True),
              parallel_config=NS(tensor_parallel_size=1,data_parallel_size=1,pipeline_parallel_size=1,
                                 enable_expert_parallel=False,enable_eplb=False),
              use_v2_model_runner=True,speculative_config=None,cache_config=NS(enable_prefix_caching=False),lora_config=None)


class ConfigurationTests(unittest.TestCase):
    def test_default_does_not_touch_runtime(self):
        cfg=Config()
        self.assertFalse(cfg.enabled)
        cfg.validate(None,device_family='unknown')
        cfg.validate_layer(runtime_name='',scheme_name='',experts=0)
        self.assertEqual(set(cfg.__dict__),{'enabled','slots','host_budget_bytes','pinned_staging_bytes','policy'})

    def test_accepted_combination(self):
        cfg=Config(enabled=True)
        cfg.validate(valid(),device_family='A2')
        cfg.validate_layer(runtime_name='Ascend910B4-1',scheme_name='AscendW8A8DynamicFusedMoEMethod',experts=256)

    def test_invalid_stack_combinations(self):
        for target,field,value in [('model_config','enforce_eager',False),('model_config','quantization','mxfp8'),
                                  ('model_config','dtype','torch.float16'),('parallel_config','tensor_parallel_size',2),
                                  ('parallel_config','data_parallel_size',2),('parallel_config','pipeline_parallel_size',2),
                                  ('parallel_config','enable_expert_parallel',True),('parallel_config','enable_eplb',True),
                                  ('cache_config','enable_prefix_caching',True)]:
            with self.subTest(field=field):
                context=valid(); setattr(getattr(context,target),field,value)
                with self.assertRaises(ValueError): Config(enabled=True).validate(context,device_family='A2')
        with self.assertRaises(ValueError): Config(enabled=True).validate(valid(),device_family='A5')
        for field in ['speculative_config','lora_config']:
            context=valid(); setattr(context,field,object())
            with self.assertRaises(ValueError): Config(enabled=True).validate(context,device_family='A2')

    def test_invalid_runtime_or_recipe(self):
        for runtime,recipe,experts in [('Ascend950','AscendW8A8DynamicFusedMoEMethod',256),
                                       ('Ascend910B4-1','MXFP',256),('Ascend910B4-1','AscendW8A8DynamicFusedMoEMethod',64)]:
            with self.assertRaises(ValueError): Config(enabled=True).validate_layer(runtime_name=runtime,scheme_name=recipe,experts=experts)

    def test_budgets_fail_closed(self):
        for kwargs in [{'slots':256},{'slots':0},{'slots':True},{'host_budget_bytes':0},{'pinned_staging_bytes':-1},{'enabled':'false'},{'policy':'unknown'}]:
            with self.assertRaises(ValueError): Config(**kwargs)


if __name__=='__main__': unittest.main()
