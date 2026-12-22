from prepare import *
import pandas as pd
from PIL import ImageFilter
from itertools import combinations
def digest(b):return hashlib.sha256(b).hexdigest()
ph=[]; small=[];hist=[]
for p,r in zip(files,rows):
    im=Image.open(p)
    assert im.format=='JPEG' and im.mode=='RGB' and im.size==(640,640) and im.bits==8
    a=im.resize((160,160))
    y=np.asarray(a.convert('L'),float)
    u=np.asarray(a.convert('HSV'),float)
    gray=im.convert('L')
    l=np.asarray(gray,float)
    dy,dx=np.gradient(l)
    lap=sum(np.roll(l,i,j) for i in (-1,1) for j in (0,1))-4*l
    z=np.asarray(gray.resize((9,8)),int)
    ph.append(np.diff(z)>0)
    small.append(np.asarray(gray.resize((64,64)),float))
    lab=np.asarray(a.convert('LAB'),float)
    rgb=np.asarray(a,float)
    for c,v in zip('RGBHSVLaby',[*rgb.transpose(2,0,1),*u.transpose(2,0,1),*lab.transpose(2,0,1),y]):
        hist.append([r['id'],c,*np.histogram(v,bins=32,range=(0,256))[0]])
        r[c]=round(v.mean(),3)
    k=int(r['id'])
    occluded=k in [10,11,12,13,20,24,27,36,41,42,44,78,116,117,123,124,125,135,142,144,145,148,158]
    r.update(bytes=p.stat().st_size,sha256=digest(p.read_bytes()),pixel_hash=digest(im.tobytes()),format=im.format,width=im.width,height=im.height,mode=im.mode,bits=im.bits,
       gray_std=y.std(),entropy=gray.entropy(),edge_fraction=(np.hypot(dx,dy)>20).mean(),lap_var=lap[1:-1,1:-1].var(),
       dark=(l<30).mean(),bright=(l>235).mean(),local_rms=np.std(y.reshape(10,16,10,16),axis=(1,3)).mean(),illumination=np.asarray(gray.resize((5,5)),float).std(),
       occlusion_risk=occluded,border_risk=k in [29,44,129,134,140,144],confidence='low' if k in [124,135,145,116] else 'moderate' if occluded else 'high',
       difficulty='hard' if occluded or r['count']>1 or r['group'] in ['foil','rice','bag','backlit'] else 'standard',
       boxes=str([x['box'] for x in prompts[r['id']]]))
def ssim(a,b):
    x,y=[v.reshape(8,8,8,8).transpose(0,2,1,3).reshape(64,64) for v in (a,b)]
    u,v=x.mean(1),y.mean(1)
    cov=((x-u[:,None])*(y-v[:,None])).mean(1)
    return np.mean((2*u*v+6.5025)*(2*cov+58.5225)/((u*u+v*v+6.5025)*(x.var(1)+y.var(1)+58.5225)))
pairs=[]
for i,j in combinations(range(len(rows)),2):
    a,b=rows[i],rows[j]
    pairs.append((a['id'],b['id'],(ph[i]!=ph[j]).sum(),ssim(small[i],small[j]),a['group']==b['group'],a['sha256']==b['sha256'],a['pixel_hash']==b['pixel_hash']))
df=pd.DataFrame(rows)
pair=pd.DataFrame(pairs,columns='first second hamming ssim same_scene exact pixel'.split()).sort_values('ssim',ascending=False)
pair.to_csv(out/'duplicate_pairs.csv',index=False)
pd.DataFrame(hist,columns=['id','channel',*range(32)]).to_csv(out/'histograms.csv',index=False)
print(pair.head(10),pair.query('not same_scene').head(),df[['bytes','y','S','gray_std','entropy','lap_var','edge_fraction']].describe().round(2))
print(df.sha256.nunique(),df.pixel_hash.nunique(),df.bytes.sum())
df.to_csv(out/'manifest.csv',index=False)
assert df.pixel_hash.nunique()==110
# Whole-scene holdout fixed before segmentation.
df['split']=np.where(df.group.isin(['pot','keys','cloth','weave']),'eval','dev')
assert df.groupby('group').split.nunique().max()==1
for name,d in [('split_manifest',df),*df.groupby('split')]:
    d[['id','path','group','count','split','sha256']].to_csv(f'splits/{name}.csv',index=False)
df[['id','group','count','difficulty','confidence']].to_csv(out/'scene_groups.csv',index=False)
json.dump(df.groupby('split').size().to_dict(),open('splits/split_summary.json','w'))
assert (df.split=='eval').sum()==22
