"""Finish the running cell and return this experiment's NPU window to its waiting queue."""
import json,os,signal,subprocess,time
from pathlib import Path
root=Path('/home/labuser/workspace/strata-w8-55217');os.chdir(root)
run=Path('screen-base.FwEkGB');q=Path('service-qualification.WXjO1w');cid=(run/'container.txt').read_text().strip();name=f'strata-hybrid-{run.name}'
info=json.loads(subprocess.check_output(['sudo','-n','docker','inspect',cid]))[0];assert info['Name']=='/'+name and info['Image']=='sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802' and info['State']['Running']
assert not (q/'screen-rotation.json').exists()
def argv(pid):return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]
parent=1213535;fd=os.pidfd_open(parent);assert argv(parent)==[b'bash',b'run_eager_screen.sh',b'base',b'g1-candidate.3hVkQW']
assert argv(776826)[1:3]==[b'continue_eager_screen.sh',b'g1-candidate.3hVkQW'] and argv(1057699)[1:]==[b'continue_g6_quick.sh',b'776826'] and argv(1298983)[1:]==[b'continue_remaining_screen.sh',b'1057699']
assert Path(f'/proc/{parent}/cwd').resolve()==root
# Freeze the outer launcher only, while its independent cell/client keeps running.
signal.pidfd_send_signal(fd,signal.SIGSTOP);switched=False
try:
    for _ in range(100):
        if 'T' in Path(f'/proc/{parent}/stat').read_text().split(') ')[1].split()[0]:break
        time.sleep(.02)
    else:raise ValueError('launcher was not stopped')
    running=[]
    for pid in Path(f'/proc/{parent}/task/{parent}/children').read_text().split():
        try:args=argv(pid)
        except FileNotFoundError:continue
        if len(args)>4 and args[1]==b'w8_service_cell.py' and args[4]==name.encode():running.append(Path(os.fsdecode(args[3])))
    assert len(running)<=1
    if running:
        d=running[0];assert d.parent.resolve()==(root/run/'cells').resolve()
        for _ in range(14400):
            if (d/'summary.json').is_file():break
            time.sleep(.5)
        else:raise TimeoutError(str(d))
        s=json.loads((d/'summary.json').read_bytes()); assert s['ok']==s['attempted'] and s['full_concurrency_seen']
    completed=sorted(p.parent.name for p in (run/'cells').glob('*/summary.json'));assert '1024-128-c8' in completed and '1024-128-c16' in completed
    assert subprocess.check_output(['sudo','-n','docker','inspect','--format','{{.State.Running}}',cid]).strip()==b'true'
    (q/'screen-rotation.json').write_text(json.dumps(dict(container=cid,run=run.name,completed=completed,current=running[0].name if running else None,reason='resume paired arm after CLI manifest audit repair; completed cells reused when finishing baseline',resume_pid=1298983),indent=2));signal.pidfd_send_signal(fd,signal.SIGTERM);switched=True
finally:
    signal.pidfd_send_signal(fd,signal.SIGCONT);os.close(fd)
print('rotated' if switched else 'resumed',flush=True)
