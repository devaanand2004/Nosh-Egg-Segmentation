from core import *
from scipy.optimize import linear_sum_assignment

def inspect_video(path):
    cap=cv.VideoCapture(str(path))
    assert cap.isOpened(),path
    fps=cap.get(cv.CAP_PROP_FPS)
    n=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    assert n>0 and fps>0
    print('Width, height, FPS, frames, seconds',cap.get(3),cap.get(4),fps,n,n/fps)
    fig,axes=plt.subplots(3,3,figsize=(15,10))
    for ax,i in zip(axes.flat,np.linspace(0,n-1,9,dtype=int)):
        cap.set(cv.CAP_PROP_POS_FRAMES,int(i))
        ok,a=cap.read()
        if ok:ax.imshow(a[:,:,::-1])
        ax.set_title(f'{i/fps:.1f}s');ax.axis('off')
    cap.release();fig.tight_layout();fig.savefig('frames.jpg');plt.show();plt.close(fig)

def track(path,config):
    from tabletop import run
    from PIL import Image
    cap=cv.VideoCapture(str(path))
    fps=cap.get(5)
    assert cap.isOpened() and fps>0
    w,h=960,540
    out=cv.VideoWriter('tracked_eggs.mp4',cv.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    assert out.isOpened()
    def frames():
        i=0
        while True:
            ok,a=cap.read()
            if not ok:break
            def rgb(size):
                return cv.cvtColor(cv.resize(a,size,interpolation=cv.INTER_NEAREST),cv.COLOR_BGR2RGB)
            yield i,Image.fromarray(rgb((w,h))),rgb((384,216))
            i+=1
    try:
        run(frames(),lambda im,i:out.write(cv.cvtColor(np.asarray(im),cv.COLOR_RGB2BGR)),fps,w,h)
    finally:
        out.release();cap.release()
    cap=cv.VideoCapture('tracked_eggs.mp4')
    assert abs(cap.get(5)-fps)<.1
    count=0
    while True:
        ok,img=cap.read()
        if not ok:break
        assert img.shape[:2]==(h,w)
        count+=1
    cap.release()
    data=json.loads(Path('tracking_summary.json').read_text())
    assert count==data['frames']>0
    data['image_config_for_comparison']=config
    Path('tracking_summary.json').write_text(json.dumps(data,indent=2))

