import os, sys, time
sys.path.insert(0, os.path.expanduser("~/q4speed/shim")); sys.path.insert(1, os.path.expanduser("~/shim"))
import numpy as np, tgcu_api as A
t=time.time(); A.init(); print("init s", round(time.time()-t,1))
print("mem_info", A.mem_info())
n=64<<20; va=A.malloc(n)
src=np.random.randint(0,255,n,dtype=np.uint8); dst=np.zeros(n,np.uint8)
t=time.time(); A.h2d(va, src.ctypes.data, n); A.synchronize(); th=time.time()-t
t=time.time(); A.d2h(dst.ctypes.data, va, n); A.synchronize(); td=time.time()-t
print("h2d MB/s", round(n/th/1e6), "d2h MB/s", round(n/td/1e6), "equal", bool((src==dst).all()))
A.free(va); A.synchronize(); print("ok")
