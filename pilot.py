import pandas as pd, numpy as np, json, time
from PIL import Image,ImageDraw,ImageFilter
from pathlib import Path
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('..')
d=pd.read_csv('splits/dev.csv')
assert len(d)==88 and set(d.split)=={'dev'}
P=json.load(open('annotations/prompts.json'))
data=[]
gallery=Image.new('RGB',(800,8*156),'white')
ids=[10,21,24,27,103,107,118,142]
for r in d.itertuples():
    a=Image.open(root/r.path)
    y=np.array(a.convert('L').filter(ImageFilter.GaussianBlur(1.2)))
    h=np.bincount(y.ravel(),minlength=256)/y.size
    p=h.cumsum();q=(h*np.arange(256)).cumsum()
    t=np.argmax((q[-1]*p-q)**2/np.maximum(p*(1-p),1e-12))
    _,s,v=np.array(a.convert('HSV')).transpose(2,0,1)
    rect=np.zeros_like(y,bool)
    for obj in P[str(r.id)]:
        x1,y1,x2,y2=obj['box']
        rect[y1:y2+1,x1:x2+1]=True
    for j,(name,m) in enumerate([('Otsu',y>t),('S70 V140',(s<=70)&(v>=140)),('S45 V165',(s<=45)&(v>=165)),('S90 V115',(s<=90)&(v>=115))]):
        data.append(dict(id=r.id,method=name,otsu=t,selected=m.mean(),outside_pixels=(m&~rect).sum()/max(m.sum(),1),inside_coverage=m[rect].mean()))
        if r.id in ids:
            im=np.asarray(a).copy()
            im[m]=im[m]//2+[127,0,0]
            for i,img,label in [(0,a,str(r.id)),(j+1,Image.fromarray(im),name)]:
                x=i*160;top=ids.index(r.id)*156
                gallery.paste(img.resize((138,138)),(x,top))
                ImageDraw.Draw(gallery).text((x,top+139),label,fill='black')
Path('experiments').mkdir(exist_ok=True)
gallery.save('audit/pilot.jpg')
df=pd.DataFrame(data)
df.to_csv('experiments/box_diagnostics.csv',index=False)
print(df.groupby('method').mean().round(4))
print(df[df.id.isin([24,27,103])].round(3).to_string(index=False))
pairs=pd.read_csv('audit/duplicate_pairs.csv')
print(pairs.nsmallest(5,'hamming'))
manifest=pd.read_csv('audit/manifest.csv').set_index('id')
s=Image.new('RGB',(660,660),'white')
for i,row in enumerate(pairs.head(6).itertuples()):
    for j,k in enumerate([row.first,row.second]):
        x=i%2*330+j*160;y=i//2*220
        s.paste(Image.open(root/manifest.loc[k,'path']).resize((158,158)),(x,y))
        ImageDraw.Draw(s).text((x,y+160),f'{k}  SSIM {row.ssim:.3f}',fill='black')
s.save('audit/pairs.jpg')
