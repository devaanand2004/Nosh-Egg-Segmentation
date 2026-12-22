from audit import *
notes=Path('annotations/visual.txt').read_text(encoding='utf-8-sig').strip().splitlines()
assert len(files)==len(notes)==110
prompts={}
rows=[]
for p,line in zip(files,notes):
    k=p.name.split('_')[2]
    g,*coords=line.split()
    arr=np.array(coords,int).reshape(-1,4)
    prompts[k]=[dict(box=np.clip(np.rint((a+[-4,-4,4,4])*640/178),0,639).astype(int).tolist(),
                     points=[np.rint((a[:2]+a[2:])*320/178).astype(int).tolist()],labels=[1]) for a in arr]
    rows.append(dict(id=k,path=p.relative_to(root).as_posix(),group=g,count=len(arr)))
for k,xy in [('42',[74,21]),('117',[85,51]),('142',[65,46])]:
    prompts[k][0]['points']=[np.rint(np.array(xy)*640/178).astype(int).tolist()]
json.dump(prompts,open('annotations/prompts.json','w'),indent=1)
sheets(prompts)
from collections import Counter
print(Counter(r['group'] for r in rows),Counter(r['count'] for r in rows))
json.dump(rows,open('audit/groups.json','w'))
s=Image.new('RGB',(1296,1200))
for i in range(4):s.paste(Image.open(f'audit/boxes{i}.jpg').resize((648,600)),(648*(i%2),600*(i//2)))
s.save('check.jpg',quality=90)
