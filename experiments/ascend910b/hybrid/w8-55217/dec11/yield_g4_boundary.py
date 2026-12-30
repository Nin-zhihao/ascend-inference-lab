"""Yield the inherited board reservation only at the completed G4 baseline/candidate boundary."""
import fcntl,json,os,sys,time
from pathlib import Path
from audit_g4_capacity import envelope,evidence


def handoff(q,fd):
    lock=Path('service-qualification.WXjO1w/v2-board.lock');assert os.path.samestat(os.fstat(fd),lock.stat())
    current=Path('/proc/self/fdinfo')/str(fd)
    if 'FLOCK' not in current.read_text():raise RuntimeError('reservation ownership was not inherited')
    order=(q/'scan-order').read_text().splitlines();assert len(order)==1
    role,name=order[0].split();assert role=='base'
    for n in (1,2,4,6,8,12,16,24,32):evidence(Path(name),'base',n)
    assert json.loads((q/'envelope.json').read_bytes())==envelope(q)
    record=dict(base=name,ready_to_yield=time.time(),pid=os.getpid())
    (q/'arm-boundary.json').write_text(json.dumps(record))
    # The parent and child share this same open file description. Use a fresh
    # descriptor neither for unlocking nor for the subsequent reacquisition.
    fcntl.flock(fd,fcntl.LOCK_UN)
    # Schedulers can otherwise regrant flock to this process ahead of woken waiters.
    # Only proceed once another waiter holds this (now independent) reservation,
    # or the grace period has elapsed. Never touch a running service.
    with lock.open('r') as test:
        until=time.monotonic()+2;observed=False
        while time.monotonic()<until:
            try:fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:observed=True;break
            else:fcntl.flock(test,fcntl.LOCK_UN)
            time.sleep(.05)
    fcntl.flock(fd,fcntl.LOCK_EX)
    record.update(reacquired=time.time(),other_reservation_observed=observed);(q/'arm-boundary.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':handoff(Path(sys.argv[1]),int(sys.argv[2]))
