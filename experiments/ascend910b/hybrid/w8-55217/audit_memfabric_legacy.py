"""Probe the installed legacy offload loader in a device-free child process."""
import ctypes as C,hashlib,importlib.metadata as meta,json,os,subprocess
from pathlib import Path
import memfabric_hybrid as mf
root=Path(mf.__file__).resolve().parent;wrapper=root/'lib/libmf_acc_offload.so';off=mf.offload;dep='libmf_hybm_accoffload.so';symbol='AccOffloadSparseCopy'
strings=subprocess.check_output(['strings',str(wrapper)],text=True).splitlines();assert dep in strings and symbol in strings and 'MEMFABRIC_HYBRID_EXTEND_LIB_PATH' in strings
locations=[Path(p) for p in ['/usr/local','/opt','/sgl-workspace','/usr/lib','/lib'] if Path(p).exists()];matches=subprocess.run(['find',*map(str,locations),'-name',dep],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);assert matches.returncode==0,matches.stderr
try:target=C.CDLL(dep);present=bool(getattr(target,symbol));err=None
except (OSError,AttributeError) as e:present=False;err=str(e)
print(json.dumps(dict(package_version=meta.version('memfabric_hybrid'),wrapper=str(wrapper),wrapper_sha=hashlib.sha256(wrapper.read_bytes()).hexdigest(),required_extension=dep,required_symbol=symbol,installed_paths=matches.stdout.splitlines(),search_roots=list(map(str,locations)),configured_lib_path=os.environ.get('MEMFABRIC_HYBRID_EXTEND_LIB_PATH'),loader_can_resolve_symbol=present,loader_error=err,api={k:hasattr(off,k) for k in ['Offload','Scene','Executor','get_dva','initialize','sparse_copy']},scope='install/load diagnostic only; no NPU opened, no fabricated DVA or sparse-copy timing'),indent=2))
