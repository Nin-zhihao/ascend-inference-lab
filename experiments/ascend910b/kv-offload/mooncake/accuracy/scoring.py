import hashlib
import re
import runpy
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT.parents[4] / 'references'
REV = 'db43f92ff634bbce1c33d1fb15858aec4bba509a'
SCRIPTS = REF / ('RULER-' + REV) / 'scripts'
TASKS = {'vt': ('variable_tracking', 30), 'qa_2': ('qa', 32), 'cwe': ('common_words_extraction', 120)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def metrics():
    path = SCRIPTS / 'eval/synthetic/constants.py'
    if sha(path) != '6740467c17b8dc06b6b30f4f97e54ce8de81db0dd879f1538d0b6b5727f4bd5f':
        raise ValueError('RULER metric revision mismatch')
    return runpy.run_path(str(path))['TASKS']


def score(sample, text):
    task = TASKS[sample['task']][0]
    pred = re.sub(r'[\x00-\x1f]', '\n', text.strip()).strip()
    return metrics()[task]['metric_fn']([pred], [sample['reference_answers']])
