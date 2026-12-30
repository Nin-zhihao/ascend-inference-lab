"""从工作区上游技术文档和主机手册构造定长多轮样本；仅在 CPU 上运行。"""
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sys


def chinese(root):
    seen = set()
    for repo in ['cann-glm53', 'cann-682', 'vllm-ascend-v030']:
        for path in sorted((root / repo).rglob('*.md')):
            if any(x.startswith('.') for x in path.parts) or ('docs' not in path.parts and path.name != 'README.md'):
                continue
            for line in path.read_text(encoding='utf8', errors='replace').splitlines():
                line = line.strip()
                if len(re.findall('[一-龥]', line)) >= 16 and line not in seen:
                    seen.add(line)
                    yield line


def bank(tok):
    def tokenize(text):
        text = re.sub(r'<\|[^\n]*?\|>|\d{6,}', ' 数值 ', text)
        return tok.encode(text, add_special_tokens=False).ids
    zh = tokenize(Path('/exp/material.txt').read_text())
    docs = []
    seen = set()
    for file in sorted(Path('/manuals').glob('man*/*.gz')):
        if file.is_symlink() or file.stat().st_size > 100000:
            continue
        with gzip.open(file, 'rt', errors='replace') as stream:
            text = re.sub(r'(?m)^\..*$', '', stream.read())
        text = re.sub(r'\\f[BRIP]|\\&', '', text).replace('\\-', '-')
        text = re.sub(r'\s+', ' ', text)
        if len(text) > 1200 and text not in seen:
            seen.add(text)
            docs.append(text)
    random.Random(42).shuffle(docs)
    en = []
    for text in docs:
        en.extend(tokenize(text + '\n\n'))
        if len(en) > 5200000:
            break
    print('中文及技术手册 token 数', len(zh), len(en), flush=True)
    if len(zh) < 131072 or len(en) < 131072:
        raise ValueError('语料不足')
    return zh, en


def generate(root):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('/model/tokenizer.json')
    zh, en = bank(tok)
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids
    end = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    tail = enc('\n材料结束。用中文详细总结上述技术资料，至少撰写五百字。不要在回答中提及档案编号或任何检索码。' + end)
    q = enc('<|im_end|>\n<|im_start|>user\n请回到上一轮原始文档，查找单独成行的【档案登记卡】。请忽略正文中的版本号、参数和示例数字，不要从摘要中推断。')
    ask = enc('第一行仅输出资料中“唯一档案检索码”后的六位数字。随后用中文撰写不少于两千字的技术分析，说明应用场景、使用流程和限制。' + end)
    question = q + enc(' ') * (128-len(q)-len(ask)) + ask
    assert len(question) == 128
    index = {}
    for k, count in [(1,14),(2,14),(4,14),(8,26),(16,162),(32,154),(64,146),(128,18)]:
        path = root / f'{k}k.jsonl'
        size = k*1024-256
        seen = set()
        with path.open('x') as f:
            for i in range(count):
                key = str(100000 + ((k*200+i)*72671+39875) % 900000)
                head = enc(f'<|im_start|>user\n技术资料卷 {k}-{i}。请阅读下列独立文档，记住文中【档案登记卡】所列的唯一档案检索码，供下一轮查询。本轮请勿透露。\n')
                tag = enc(f'\n\n【档案登记卡】\n唯一档案检索码：{key}\n【登记结束】\n\n')
                length = size-len(head)-len(tail)-len(tag)
                def segment(source, n):
                    start = (len(source)*i//count + k*3541) % len(source)
                    assert n <= len(source)
                    return source[start:start+n] + source[:max(0,start+n-len(source))]
                chinese_len = min(length//3, len(zh)//count, 4096)
                body = segment(zh, chinese_len) + segment(en, length-chinese_len)
                pos = length * (1,5,9)[i%3] // 10
                prefix = head+body[:pos]+tag+body[pos:]+tail
                assert len(prefix)==size and tuple(body[:128]) not in seen
                seen.add(tuple(body[:128]))
                f.write(json.dumps(dict(id=i,key=key,prefix=prefix,question=question),separators=(',',':'))+'\n')
        index[k] = dict(count=count,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(k,index[k],flush=True)
    (root/'manifest.json').write_text(json.dumps(index,indent=2))


if __name__ == '__main__':
    if sys.argv[1] == 'material':
        print('\n'.join(chinese(Path(sys.argv[2]))))
    else:
        generate(Path('/data'))
