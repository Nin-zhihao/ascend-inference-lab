"""Compare AVX2 on real BF16 activations to the measured 910B quantization lookup table."""
import array,ctypes,hashlib,json,struct,sys
from pathlib import Path


def main(root,table_file,lib):
    manifest=json.loads((root/'extracted.json').read_bytes());expected=json.loads((root/'fixture-sha.json').read_bytes())['files'];table=array.array('b',table_file.read_bytes());table_sha=hashlib.sha256(table).hexdigest();assert table_sha=='7ee24d63282f5f91323b4b9b28cc7030dc7f688126b9200f629378d452780e83'
    dll=ctypes.CDLL(str(lib));fn=dll.strata_quantize_rows;fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_size_t]*2;fn.restype=ctypes.c_int; rows=[]
    for meta in manifest:
        stem=Path(meta['fixture']).stem;raw=(root/(stem+'.bf16')).read_bytes();assert len(raw)==4194304 and hashlib.sha256(raw).hexdigest()==meta['activation_sha'] and meta['sha256']==expected[meta['fixture']];x=array.array('H',raw);dst=array.array('b',[0])*len(x);s=array.array('f',[0])*1024;assert fn(x.buffer_info()[0],dst.buffer_info()[0],s.buffer_info()[0],1024,2048)==0
        q_errors=0;scale_errors=0
        for row in range(1024):
            v=x[row*2048:(row+1)*2048];mx=max(code&32767 for code in v);exp=mx>>7;assert 10<=exp<=244
            ref_scale=struct.pack('f',struct.unpack('f',struct.pack('I',mx<<16))[0]/127.);scale_errors+=(ref_scale!=struct.pack('f',s[row]));base=(mx&127)*9*128
            for idx,code in enumerate(v):
                mag=code&32767;gap=exp-(mag>>7);ref=table[(code>>15)*128*9*128+base+gap*128+(mag&127)] if mag and gap<=8 else 0
                q_errors+=dst[row*2048+idx]!=ref
        rows.append(dict(**meta,rows=1024,values=len(x),int8_mismatches=q_errors,scale_mismatches_vs_division=scale_errors));assert q_errors==scale_errors==0
    assert len(rows)==5;return dict(layers=rows,table_sha=table_sha,scope='Offline replay of five actual 910B prefill activation fixtures. INT8 uses the separately measured canonical NPU router table. Scale uses float32 division by 127; prior native-router comparison of that scale path is separate. No timing data.')

if __name__=='__main__':print(json.dumps(main(*map(Path,sys.argv[1:])),indent=2))
