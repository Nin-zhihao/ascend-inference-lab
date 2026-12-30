"""仅在人工核验证据后按 CLI 返回的精确行勾选一个任务。"""
import json
import pathlib
import subprocess
import sys

CHANGE = 'strata-expert-cache-ascend910b'
task_id = sys.argv[1]
cmd = ['cmd', '/c', 'openspec', 'instructions', 'apply', '--change', CHANGE, '--json']
state = json.loads(subprocess.check_output(cmd, text=True, encoding='utf-8'))
task = next(t for t in state['tasks'] if t['description'].startswith(task_id+' '))
assert not task['done'], task
path = pathlib.Path(task['sourcePath'])
lines = path.read_text(encoding='utf-8').splitlines(keepends=True)
i = task['line']-1
assert lines[i].strip() == '- [ ] '+task['description'], (i, lines[i])
lines[i] = lines[i].replace('- [ ]', '- [x]', 1)
path.write_text(''.join(lines), encoding='utf-8')
updated = json.loads(subprocess.check_output(cmd, text=True, encoding='utf-8'))
assert next(t for t in updated['tasks'] if t['id']==task['id'])['done']
print(json.dumps(updated['progress']))
