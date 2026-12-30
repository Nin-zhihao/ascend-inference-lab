"""Check every MTP tensor dtype in the real W8 shard headers without loading weights."""
import collections,hashlib,json,math,struct,sys
from pathlib import Path
r=Path(sys.argv[1]);idx=(r/'quant_model_weights.safetensors.index.json').read_bytes();assert hashlib.sha256(idx).hexdigest()=='375cade0403985c0d95be2225cde65e6c71770734254345de1d918e9c68da038';weights=json.loads(idx)['weight_map'];desc=json.loads((r/'quant_model_description.json').read_bytes());cfg=json.loads((r/'config.json').read_bytes());src={k:f for k,f in weights.items() if k.startswith('mtp.')};assert cfg['text_config']['mtp_num_hidden_layers']==1 and src;hdr={};dtype=collections.Counter();nbytes=0;hashes={}
for f in sorted(set(src.values())):
    with (r/f).open('rb') as stream:
        length,=struct.unpack('<Q',stream.read(8));assert length<100<<20;raw=stream.read(length);assert len(raw)==length;hdr[f]=json.loads(raw);hashes[f]=hashlib.sha256(raw).hexdigest()
for k,f in src.items():
    info=hdr[f][k];a,b=info['data_offsets'];assert desc[k]=='FLOAT' and info['dtype'] in ('BF16','F16','F32');sz={'BF16':2,'F16':2,'F32':4}[info['dtype']];assert b-a==sz*math.prod(info['shape']);dtype[info['dtype']]+=1;nbytes+=b-a
print(json.dumps(dict(index_sha=hashlib.sha256(idx).hexdigest(),shard_header_sha=hashes,mtp_tensors=len(src),storage_dtypes=dtype,total_tensor_bytes=nbytes,draft_number_of_layers=cfg['text_config']['mtp_num_hidden_layers'],config_choice='target ModelSlim W8, standalone draft quantization unquant; target/draft references require actual runtime evidence'),indent=2))
