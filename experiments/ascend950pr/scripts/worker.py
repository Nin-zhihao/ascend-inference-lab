"""通过 docker exec 的标准输入接收心跳，不在推理容器内安装或保存文件。"""
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import aiohttp
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncInput, async_request_openai_completions


def emit(**fields):
    print('BENCH ' + json.dumps(dict(time=time.time(), **fields)), flush=True)


async def main(job):
    loop = asyncio.get_running_loop()
    beats = asyncio.Queue()
    loop.add_reader(sys.stdin, lambda: beats.put_nowait(sys.stdin.readline().strip()))
    old = time.process_time(), time.monotonic()

    async def watchdog():
        nonlocal old
        while await asyncio.wait_for(beats.get(), 12) == 'go':
            cpu, now = time.process_time(), time.monotonic()
            rss = next(v for v in Path('/proc/self/status').read_text().splitlines() if v.startswith('VmRSS:'))
            emit(kind='client', cpu=100*(cpu-old[0])/max(now-old[1],1e-6), rss_kib=int(rss.split()[1]))
            old = cpu, now
        raise RuntimeError('Controller disconnected')

    pending = iter(range(job['n']))
    failures = 0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        async def send():
            nonlocal failures
            for i in pending:
                seed = job['seed'] + i
                # 仅从普通词表范围采样，直接提交 ID，避免文本重分词造成长度漂移。
                ids = random.Random(seed).choices(range(1000, 60000), k=job['length'])
                spec = RequestFuncInput(prompt=ids, prompt_len=0, output_len=job['output'],
                    model=job['model'], api_url=job['url']+'/v1/completions', ignore_eos=True,
                    extra_body={'temperature':0, 'seed':seed})
                emit(kind='start', index=i)
                start = time.monotonic()
                try:
                    response = await asyncio.wait_for(async_request_openai_completions(
                        request_func_input=spec, session=session, pbar=None), 1800)
                except asyncio.TimeoutError:
                    emit(kind='result',index=i,seed=seed,start=start,end=time.monotonic(),error='timeout')
                    raise
                end = time.monotonic()
                error = response.error[-300:] if not response.success else ''
                emit(kind='result', index=i, seed=seed, start=start, end=end,
                     error=error or ('' if response.success else 'request failed'),
                     inputs=response.prompt_len, outputs=response.output_tokens,
                     ttft=response.ttft, itl=response.itl, success=response.success)
                failures = 0 if response.success else failures+1
                if failures >= 3 or 'timeout' in error.lower() or 'out of memory' in error.lower() or end-start >= 1800:
                    raise RuntimeError('Request safety stop')

        emit(kind='ready')
        if await asyncio.wait_for(beats.get(), 12) != 'go':
            raise RuntimeError('No start authorization')
        guard = asyncio.create_task(watchdog())
        tasks = asyncio.gather(*(send() for _ in range(job['c'])))
        done, _ = await asyncio.wait([guard,tasks], return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        guard.cancel()
        emit(kind='done')


asyncio.run(main(json.loads(sys.argv[1])))
