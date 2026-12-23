from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
def examples(root):
 P=Path('.')
 for k in (4,6,145,17,113,128):
  r=pd.read_csv('splits/split_manifest.csv').set_index('id').loc[k]
  a=Image.open(root/r.path).convert('RGB')
  b=np.asarray(Image.open(P/f'references/{k}/union.png'))>0
  m=np.asarray(Image.open(P/f'results/masks/{k}.png'))>0
  e=np.array(a)//3;e[b&m]=[0,200,140];e[m&~b]=[245,70,45];e[b&~m]=[70,135,255]
  strip=Image.new('RGB',(2560,640))
  for i,v in enumerate([a,Image.open(P/f'references/{k}/overlay.jpg'),Image.open(P/f'results/masks/{k}.png'),Image.fromarray(e)]):strip.paste(v,(640*i,0))
  strip.resize((1456,364)).save(P/f'results/case{k}.jpg',quality=94)
 