"""Exhaustive peak/tie regression for the standalone BF16 input quantizer (stdlib only)."""
import array,ctypes,json,struct,sys

def f32(x):return struct.unpack('f',struct.pack('f',x))[0]
def from_bits(bits):return struct.unpack('f',struct.pack('I',bits<<16))[0]

def verify(lib):
    dll=ctypes.CDLL(lib);fn=dll.strata_quantize_rows;fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_size_t]*2;fn.restype=ctypes.c_int
    rows=[];out=[];scale_bits=[]
    for peak in range(8*128,255*128):
        half=peak-128;codes=[peak,half,half-1,half+1,max(0,peak-511),0,peak-1,max(0,peak-235)];codes+= [x|0x8000 for x in codes];rows.extend(codes);top=from_bits(peak);sc=f32(top/127);scale_bits.append(sc)
        for code in codes:
            value=from_bits(code);q=round(f32(value/sc))
            if abs(value)==top*.5 and 10<=peak//128<=244:
                if peak%128 in (20,21,50):q=64 if value>0 else -64
                if peak%128 in (82,83,111,112):q=63 if value>0 else -63
            out.append(max(-128,min(127,q)))
    n=len(scale_bits);x=array.array('H',rows);dst=array.array('b',[0])*len(rows);scales=array.array('f',[0])*n
    def ptr(a):return a.buffer_info()[0]
    assert fn(ptr(x),ptr(dst),ptr(scales),n,16)==0 and scales.tobytes()==array.array('f',scale_bits).tobytes() and dst.tobytes()==array.array('b',out).tobytes()
    for code,rc in ((0,0),(32768,0),(1,1),(0x7f80,1),(0xffc1,1)):
        z=array.array('H',[code]*16);assert fn(ptr(z),ptr(dst),ptr(scales),1,16)==rc
        if rc==0:assert list(dst[:16])==[0]*16 and scales[0]==0
    assert fn(ptr(x),ptr(dst),ptr(scales),1,15)==-1
    return dict(peak_rows=n,compared_lanes=len(rows),magnitude_exponents=[8,254],checks='BF16 source signs, all peak mantissas, half-peak and neighbors, zero, reduced-range fallback, nonfinite and incompatible width. Scalar IEEE-float32 reference; no board or full-model claim.')

def replay_board(lib, table_file):
    from pathlib import Path
    import hashlib
    raw=Path(table_file).read_bytes();assert len(raw)==2*128*9*128
    dll=ctypes.CDLL(lib);fn=dll.strata_quantize_rows;fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_size_t]*2;fn.restype=ctypes.c_int
    src=array.array('H');width=2048
    for sign in (0,1):
        for mantissa in range(128):
            peak=127*128+mantissa
            codes=[min(peak,(127-gap)*128+m)|(sign<<15) for gap in range(9) for m in range(128)]
            src.extend(codes+[0]*(width-len(codes)-1)+[peak])
    dst=array.array('b',[0])*len(src);sc=array.array('f',[0])*256
    assert fn(src.buffer_info()[0],dst.buffer_info()[0],sc.buffer_info()[0],256,width)==0
    computed=b''.join(dst[i*width:i*width+9*128].tobytes() for i in range(256));assert computed==raw
    return dict(board_table_sha256=hashlib.sha256(raw).hexdigest(),compared_native_output_codes=len(computed),mismatches=0,scope='Exact signed INT8 output from archived 910B npu_moe_init_routing_v2 Cartesian input table at exponent 127. Table does not store per-row floating scales; those are checked against the scalar reference separately.')

if __name__=='__main__':
    result=verify(sys.argv[1]);
    if len(sys.argv)==3:result.update(replay_board(sys.argv[1],sys.argv[2]))
    print(json.dumps(result,indent=2))