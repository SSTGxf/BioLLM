"""Test-only executable stand-in: exercises wrapper process/checkpoint contract.

This fixture does not train any model and must never be used as GPU evidence.
"""
import struct
import sys
from pathlib import Path

mode=sys.argv[1]
if mode=="train":
    checkpoint=Path(sys.argv[2])
    step=int(sys.argv[3])
    batch,t,d,h,n,v=map(int,sys.argv[4:10])
    count=4+13*n
    parameters=v*d+t*d+n*(12*d*d+10*d)+2*d
    with checkpoint.open("xb") as f:
        f.write(struct.pack("<12IQ",0x32435442,1,batch,t,d,h,n,v,0,0,step,count,42))
        f.write(bytes(parameters*12))
    print(f"step={step} loss=2.5 lr=0.001 tokens_per_second=4")
    print("validation_loss=3.0 validation_batches=4")
    print("PASS")
else:
    raise SystemExit("unknown fixture action")
