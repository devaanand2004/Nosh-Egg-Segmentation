"""Two-object tracker for the supplied Mocomi tabletop clip."""
import csv,json,itertools
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont

def components(mask):
    # Merge horizontally contiguous runs on successive rows.
    prev=[]
    for y,row in enumerate(mask):
        curr=[]
        for l,r in np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2):
            neighbors=[q for a,b,q in prev if a<=r and b>=l]
            group=neighbors[0] if neighbors else []
            for other in neighbors[1:]:
                if other is group:continue
                group.extend(other)
                for entry in prev+curr:
                    if entry[2] is other:entry[2]=group
            group.append((y,l,r))
            curr.append([l,r,group])
        ids={id(q) for _,_,q in curr}
        for a,b,q in prev:
            if id(q) not in ids:
                yield q
                ids.add(id(q))
        prev=curr

def detect(a):
    hi=a.max(2).astype(int)
    lo=a.min(2)
    mask=(hi>=176)&((hi-lo)*255<=hi*63)
    mask[:83]=False
    mask[181:]=False
    m=Image.fromarray(mask.astype('uint8')*255).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    out=[]
    for runs in components(np.asarray(m)>0):
        ys,ls,rs=np.array(runs).T
        x,y=ls.min(),ys.min()
        w,h=rs.max()-x,ys.max()-y+1
        area=(rs-ls).sum()
        if not (420<area<2550 and 18<=w<=68 and 16<=h<=59 and area>.42*w*h):continue
        pos=np.array([np.average((ls+rs-1)/2,weights=rs-ls),np.average(ys,weights=rs-ls)])
        out.append((pos,int(area),(x,y,w,h),runs))
    return sorted(out,key=lambda d:-d[1])[:2]

def run(frames,write,fps,w,h):
    for folder in ['tracking_examples','tracking_failure_cases']:
        Path(folder).mkdir(exist_ok=True)
    sx,sy=w/384,h/216
    colors=['#25F3CB','#FFB831']
    font=ImageFont.load_default(size=round(w/52))
    tracks={};rows=[];counts=[0]*3;serial=0
    for i,im,small in frames:
        det=detect(small)
        # Enumerate all partial assignments (at most two objects).
        opts=[]
        for k,t in tracks.items():
            costs={-1:1.25}
            for j,(p,area,*_) in enumerate(det):
                gate=18*25/fps+8*t['lost']*25/fps
                delta=np.linalg.norm(p-t['p']-t['v'])
                if delta<gate:
                    costs[j]=delta/gate+.12*abs(np.log(area/1600))
            opts.append(costs)
        valid=(js for js in itertools.product(*opts) if len(set(js)-{-1})==sum(j>=0 for j in js))
        choice=min(valid,key=lambda js:sum(o[j] for o,j in zip(opts,js)))
        matches={}
        failure=False
        for k,j in zip(list(tracks),choice):
            t=tracks[k]
            if j>=0:
                matches[k]=j
                continue
            t['lost']+=1
            t['v']*=.6
            failure |= t['lost']==1
            remove=t['lost']>round(4*fps)
            rows.append([i,i/fps,k,*([None]*7),'removed' if remove else 'lost'])
            if remove:del tracks[k]
        for j in sorted(set(range(len(det)))-set(choice),key=lambda j:det[j][0][0]):
            if len(tracks)>=2:break
            serial+=1
            tracks[serial]=dict(p=det[j][0],v=np.zeros(2),hits=0,lost=0,trail=[])
            matches[serial]=j
        counts[len(matches)]+=1
        draw=ImageDraw.Draw(im)
        def label(x,y,s,c):
            draw.text((x,y),s,font=font,fill=c,stroke_width=2,stroke_fill='#102032')
        for k,j in matches.items():
            t=tracks[k]
            p,area,(x,y,bw,bh),runs=det[j]
            if t['lost']:t.update(trail=[],v=np.zeros(2))
            else:t['v']=.55*t['v']+.45*(p-t['p'])
            t.update(p=p,hits=t['hits']+1,lost=0)
            xy=tuple(np.rint(p*[sx,sy]).astype(int))
            t['trail']=(t['trail']+[xy])[-round(.7*fps):]
            color=colors[(k-1)%2]
            for yy,l,r in runs:
                for edge in [l,r]:draw.line((edge*sx,yy*sy,edge*sx,(yy+1)*sy),color,3)
                if yy in (y,y+bh-1):draw.line((l*sx,yy*sy,r*sx,yy*sy),color,3)
            draw.line(t['trail'],color,3)
            draw.ellipse((xy[0]-5,xy[1]-5,xy[0]+5,xy[1]+5),color,'black')
            label(int(x*sx),int(y*sy)-round(w/36),f'Egg {k}',color)
            rows.append([i,i/fps,k,*xy,round(x*sx),round(y*sy),round(bw*sx),round(bh*sy),round(area*sx*sy),'confirmed' if t['hits']>1 else 'tentative'])
        label(14,12,f'Frame {i:04d}    Visible {len(matches)}','white')
        if i%round(2*fps)==0:im.save(f'tracking_examples/{i}.jpg',quality=90)
        if failure:im.save(f'tracking_failure_cases/{i}.jpg',quality=90)
        write(im,i)
        if i%250==0:print(i,counts,flush=True)
    with open('tracks.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('frame seconds id cx cy x y width height area status'.split())
        writer.writerows(rows)
    summary=dict(frames=i+1,fps=fps,width=w,height=h,ids_created=serial,frames_by_visible_count=counts)
    Path('tracking_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary)

def windows(path):
    from winmedia import Reader,Writer
    src=Reader(path)
    assert (src.w,src.fps)==(1920,25) and src.h>=1080
    out=Writer('tracked_eggs.mp4',960,540,25)
    def frames():
        for i,_,a in src.frames():
            yield i,Image.fromarray(a[:1080:2,::2,::-1]),a[:1080:5,::5,::-1]
    def write(im,i):
        out.add(im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).convert('RGBA').tobytes('raw','BGRA'),i)
    run(frames(),write,25,960,540)
    out.close()
    check=Reader('tracked_eggs.mp4')
    assert check.w==960 and check.fps==25
    for i,t,a in check.frames():
        if i in [300,625,800,950]:Image.fromarray(a[:540:2,::2,::-1]).save(f'check{i}.jpg')
    assert i==1499
    print('Verified',i+1,t)

if __name__=='__main__':
    import sys
    windows(sys.argv[1])

