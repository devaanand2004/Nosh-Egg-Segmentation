import ctypes as C,uuid,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
P=C.c_void_p;U=C.c_uint32;Q=C.c_uint64;ref=C.byref
def guid(s):return C.create_string_buffer(uuid.UUID(s).bytes_le)
def ck(x):
    if x<0:raise OSError(hex(x&0xffffffff))
def call(obj,i,*args):
    fn=C.cast(obj,C.POINTER(C.POINTER(P)))[0][i]
    return C.WINFUNCTYPE(C.c_long,P,*[U if type(a)==int else type(a) if isinstance(a,C._SimpleCData) else P for a in args])(fn)(obj,*args)
def do(*a):ck(call(*a))
def release(p):
    if p:call(p,2)
mf=C.windll.mfplat
rw=C.windll.mfreadwrite
C.windll.ole32.CoInitializeEx(None,0)
ck(mf.MFStartup(0x20070,0))
major=guid('48eba18e-f8c9-4687-bf11-0a74c9f96a8f')
sub=guid('f7e34c9a-42e8-4714-b74b-cb29d72c35e5')
video=guid('73646976-0000-0010-8000-00aa00389b71')
rgb=guid('00000016-0000-0010-8000-00aa00389b71')
size=guid('1652c33d-d6b2-4012-b834-72030849a37d')
rate=guid('c459a2e8-3d2c-4e44-b132-fee5156c7bb0')
stream=0xfffffffc
def media(subtype):
    t=P();ck(mf.MFCreateMediaType(ref(t)))
    do(t,24,major,video);do(t,24,sub,subtype)
    return t
class Reader:
    def __init__(self,path):
        a=P();ck(mf.MFCreateAttributes(ref(a),1))
        do(a,21,guid('fb394f3d-ccf1-42ee-bbb3-f9b845d5681d'),1)
        r=self.r=P()
        ck(rw.MFCreateSourceReaderFromURL(str(Path(path).resolve()),a,ref(r)))
        release(a)
        do(r,4,0xfffffffe,0);do(r,4,stream,1)
        t=media(rgb);do(r,7,stream,None,t);release(t)
        t=P();do(r,6,stream,ref(t))
        def pair(key):
            n=Q();do(t,8,key,ref(n));return divmod(n.value,2**32)
        self.w,self.h=pair(size);self.num,self.den=pair(rate)
        self.fps=self.num/self.den
        print(self.w,self.h,self.num,self.den,flush=True)
        release(t)
    def frames(self,step=1):
        n=0
        while True:
            sample=P();flags=U();ts=Q()
            do(self.r,9,stream,0,None,ref(flags),ref(ts),ref(sample))
            if flags.value&2:break
            if not sample:continue
            if n%step==0:
                b=P();do(sample,41,ref(b))
                addr=P();length=U();do(b,3,ref(addr),None,ref(length))
                raw=C.string_at(addr,length.value)
                do(b,4);release(b)
                a=np.frombuffer(raw,'uint8').reshape(-1,self.w,4)[:self.h,:,:3]
                yield n,ts.value,a
            release(sample);n+=1
        release(self.r)
if __name__=='__main__':
    r=Reader(sys.argv[1])
    frames=[]
    for n,t,a in r.frames(round(r.fps*3)):
        im=Image.fromarray(a[:,:,::-1]).resize((190,108))
        ImageDraw.Draw(im).text((3,2),str(round(t/1e7,1)),fill='red')
        frames.append(im)
        if n==0:im.save('first.jpg')
    s=Image.new('RGB',(1140,108*((len(frames)+5)//6)))
    for i,a in enumerate(frames):s.paste(a,(i%6*190,i//6*108))
    s.save('video_grid.jpg');print(len(frames))
class Writer:
    def __init__(self,path,w,h,fps):
        self.wr=P()
        self.dt=round(1e7/fps)
        ck(rw.MFCreateSinkWriterFromURL(str(Path(path).resolve()),None,None,ref(self.wr)))
        def typ(g):
            t=media(g); do(t,22,size,Q((w<<32)|h)); do(t,22,rate,Q((fps<<32)|1))
            do(t,21,guid('e2724bb8-e676-4806-b4b2-a8d6efb44ccd'),2)
            do(t,22,guid('c6376a1e-8d0a-4027-be45-6d9a0ad39bb6'),Q((1<<32)|1))
            return t
        t=typ(guid('34363248-0000-0010-8000-00aa00389b71'))
        do(t,21,guid('20332624-fb0d-4d9e-bd0d-cbf6786c102e'),3200000)
        ix=U();do(self.wr,3,t,ref(ix));release(t)
        t=typ(rgb);do(self.wr,4,0,t,None);release(t);do(self.wr,5)
    def add(self,raw,n):
        b=P();ck(mf.MFCreateMemoryBuffer(len(raw),ref(b)));addr=P()
        do(b,3,ref(addr),None,None);C.memmove(addr,raw,len(raw));do(b,4);do(b,6,len(raw))
        s=P();ck(mf.MFCreateSample(ref(s)));do(s,42,b);do(s,36,Q(n*self.dt));do(s,38,Q(self.dt));do(self.wr,6,0,s);release(s);release(b)
    def close(self):do(self.wr,11);release(self.wr)

