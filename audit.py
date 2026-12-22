from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np, hashlib, csv, json, sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('..')
out=Path('audit')
out.mkdir(exist_ok=True)
files=sorted([p for d in ('train','test','valid') for p in (root/d).rglob('*') if p.is_file()],key=lambda p:int(p.name.split('_')[2]))
def sheets(boxes={}):
    for j in range(0,len(files),30):
        s=Image.new('RGB',(6*180,5*200),'#102436')
        draw=ImageDraw.Draw(s)
        for n,p in enumerate(files[j:j+30]):
            k=str(int(p.name.split('_')[2]))
            x,y=n%6*180,n//6*200
            a=Image.open(p).convert('RGB')
            for b in boxes.get(k,[]):
                ImageDraw.Draw(a).rectangle(b['box'],outline='lime',width=5)
            s.paste(a.resize((178,178)),(x,y))
            draw.text((x+4,y+179),k,fill='white',font=ImageFont.load_default(size=16))
        s.save(out/f"{'boxes' if boxes else 'sheet'}{j//30}.jpg",quality=92)
if __name__=='__main__':
    sheets(json.load(open('annotations/prompts.json')) if '--boxes' in sys.argv else {})
