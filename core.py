from pathlib import Path
import json, hashlib, time, os, random, shutil
import numpy as np, cv2 as cv, pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from datetime import datetime, timezone
cv.setNumThreads(1)
random.seed(42)
np.random.seed(42)
cv.setRNGSeed(42)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,a):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    assert cv.imwrite(str(p),a)

def read(p,gray=False):
    a=cv.imread(str(p),0 if gray else 1)
    if a is None: raise FileNotFoundError(p)
    return a

def metrics(pred,ref,tol=3):
    a,b=pred>0,ref>0
    assert a.shape==b.shape
    tp=int((a&b).sum())
    fp=int((a&~b).sum())
    fn=int((~a&b).sum())
    def ratio(n,d): return n/d if d else float(not (fp+fn))
    def boundary(x):
        v=x.astype('uint8')
        return x & (cv.erode(v,np.ones((3,3),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)==0)
    e,f=boundary(a),boundary(b)
    def hit(x,y):
        if not x.any() or not y.any():return float(not (x.any() or y.any()))
        return float((distance_transform_edt(~y)[x]<=tol).mean())
    p,r=hit(e,f),hit(f,e)
    return dict(tp=tp,fp=fp,fn=fn,iou=ratio(tp,tp+fp+fn),dice=ratio(2*tp,2*tp+fp+fn),
        precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),boundary=2*p*r/(p+r) if p+r else 0,
        area_error=(fp-fn)/(tp+fn) if tp+fn else (np.nan if fp else 0))

def test_metrics():
    a=np.zeros((32,32),np.uint8)
    b=a.copy(); b[:10,:10]=255
    c=np.roll(b,5,0)
    for x,y,want in [(a,a,1),(b,b,1),(a,b,0),(b,a,0),(b,c,1/3),(b,np.roll(b,14,0),0)]:
        assert np.isclose(metrics(x,y)['iou'],want)
    assert metrics(b,b)['boundary']==1 and metrics(a,b)['dice']==0

def segment_eggs(image_bgr,config):
    h,w=image_bgr.shape[:2]
    gray=cv.GaussianBlur(cv.cvtColor(image_bgr,cv.COLOR_BGR2GRAY),(5,5),1.2)
    hsv=cv.cvtColor(image_bgr,cv.COLOR_BGR2HSV)
    v,s=hsv[:,:,2],hsv[:,:,1]
    mode=config['mode']
    if mode=='otsu':
        m=cv.threshold(gray,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)[1]
    elif mode=='local':
        m=cv.adaptiveThreshold(gray,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY,101,-3)
    else:
        m=np.uint8((s<=config['sat']) & (v>=config['value']))*255
    raw=m.copy()
    def kernel(f):
        k=2*max(1,round(min(h,w)*f/2))+1
        return cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k))
    if config.get('clean'):
        m=cv.morphologyEx(m,cv.MORPH_OPEN,kernel(.008))
        m=cv.morphologyEx(m,cv.MORPH_CLOSE,kernel(.02))
    instances=[]
    info=[]
    for c in cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        area=cv.contourArea(c)
        if config.get('area_filter',True) and not .007*h*w<=area<=.62*h*w:continue
        solidity=area/max(1,cv.contourArea(cv.convexHull(c)))
        circ=4*np.pi*area/max(1,cv.arcLength(c,True)**2)
        axes=cv.minAreaRect(c)[1]
        aspect=min(axes)/max(max(axes),1)
        score=.45*solidity+.35*circ+.2*aspect
        info.append([area,score])
        if config.get('shape') and score<config.get('threshold',.72):continue
        mask=cv.drawContours(np.zeros_like(m),[c],-1,255,-1)
        if config.get('refine'):
            seeds=np.where(cv.dilate(mask,kernel(.055))>0,cv.GC_PR_BGD,cv.GC_BGD).astype('uint8')
            seeds[mask>0]=cv.GC_PR_FGD
            seeds[cv.erode(mask,kernel(.035))>0]=cv.GC_FGD
            if (seeds==1).any() and (seeds==0).any():
                cv.setRNGSeed(42)
                cv.grabCut(image_bgr,seeds,None,None,None,2,cv.GC_INIT_WITH_MASK)
                mask=(seeds%2)*255
        instances.append(mask)
    union=np.zeros_like(m)
    for mask in instances:union|=mask
    return union,instances,dict(raw=raw,clean=m,candidates=info)

def references(root,df,checkpoint):
    import torch
    from segment_anything import sam_model_registry,SamPredictor
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    model=sam_model_registry['vit_b'](checkpoint=str(checkpoint)).to(device).eval()
    predictor=SamPredictor(model)
    prompts=json.load(open('annotations/prompts.json'))
    tag=sha(checkpoint)
    base=Path('references')
    with torch.inference_mode():
        for row in tqdm(list(df.itertuples())):
            k=str(row.id)
            spec=prompts[k]
            folder=base/k
            meta=folder/'meta.json'
            key=[tag,row.sha256,spec]
            if meta.exists() and json.load(open(meta))['key']==key and all((folder/name).exists() for name in ['union.png','overlay.jpg']+[f'{j}.png' for j in range(len(spec))]):continue
            im=read(root/row.path)
            predictor.set_image(cv.cvtColor(im,cv.COLOR_BGR2RGB))
            union=np.zeros(im.shape[:2],np.uint8)
            records=[]
            for j,p in enumerate(spec):
                masks,scores,_=predictor.predict(point_coords=np.array(p['points']),point_labels=np.array(p['labels']),box=np.array(p['box']),multimask_output=True)
                idx=int(p.get('candidate',np.argmax(scores)))
                mask=masks[idx].astype('uint8')*255
                assert mask.shape==union.shape and mask.any()
                save(folder/f'{j}.png',mask)
                union|=mask
                records.append(dict(scores=scores.tolist(),choice=idx))
            save(folder/'union.png',union)
            preview=im.copy()
            preview[union>0]=(0,0,255)
            save(folder/'overlay.jpg',cv.addWeighted(preview,.45,im,.55,0))
            meta.write_text(json.dumps(dict(key=key,records=records)))
    del predictor,model
    if device=='cuda':torch.cuda.empty_cache()

def qc(df):
    for i in range(0,len(df),16):
        fig,axs=plt.subplots(4,4,figsize=(15,15))
        for ax in axs.flat:ax.axis('off')
        for ax,r in zip(axs.flat,df.iloc[i:i+16].itertuples()):
            path=Path('references')/str(r.id)
            mask=read(path/'union.png',True)
            assert mask.shape==(640,640) and set(np.unique(mask))=={0,255}
            ax.imshow(read(path/'overlay.jpg')[:,:,::-1]);ax.set_title(str(r.id))
        fig.tight_layout();fig.savefig(f'references/review{i}.jpg');plt.show();plt.close(fig)
