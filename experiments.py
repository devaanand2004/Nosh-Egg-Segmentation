from core import *
E=Path('experiments')
R=Path('results')
def features(root,dev):
    data=[]
    for r in dev.itertuples():
        a=read(root/r.path)
        mask=read(f'references/{r.id}/union.png',True)>0
        y=cv.cvtColor(a,cv.COLOR_BGR2GRAY).astype('float32')
        std=np.sqrt(np.maximum(0,cv.blur(y*y,(9,9))-cv.blur(y,(9,9))**2))
        grad=np.hypot(*np.gradient(y))
        for name,x in [('fg',mask),('bg',~mask)]:
            v=np.column_stack([cv.cvtColor(a,cv.COLOR_BGR2LAB)[x],cv.cvtColor(a,cv.COLOR_BGR2HSV)[x],std[x],grad[x]])
            data.append([r.id,name,x.mean(),*np.median(v,axis=0)])
    tab=pd.DataFrame(data,columns='id region fraction L a b H S V texture gradient'.split())
    tab.to_csv('audit/dev_features.csv',index=False)
    print(tab.groupby('region').median())
    return tab

def run(root,df,cfg,name,folder=E):
    (folder/'per_image_metrics').mkdir(exist_ok=True,parents=True)
    rows=[]
    for r in tqdm(list(df.itertuples()),desc=name):
        a=read(root/r.path)
        b=read(f'references/{r.id}/union.png',True)
        t=time.perf_counter()
        m,inst,debug=segment_eggs(a,cfg)
        ms=1000*(time.perf_counter()-t)
        rows.append(dict(id=r.id,group=r.group,ms=ms,n=len(inst),expected=r.count,**metrics(m,b)))
        if folder==R:
            for key in ['raw','clean']:save(R/key/f'{r.id}.png',debug[key])
            save(R/'masks'/f'{r.id}.png',m)
    d=pd.DataFrame(rows)
    d.to_csv(folder/'per_image_metrics'/f'{name}.csv',index=False)
    return d

def search(root,dev,tab):
    assert set(dev.split)=={'dev'} and len(dev)==88
    fg=tab.query("region=='fg'")
    base=dict(mode='color',sat=int(np.clip(fg.S.quantile(.9)+15,30,110)),value=int(np.clip(fg.V.quantile(.1)-20,65,210)))
    variants=[('otsu',dict(mode='otsu'),'Separate bright shells from dark surfaces'),
        ('color',base,'Reject saturated surfaces using dev shell medians'),
        ('local',dict(mode='local'),'Test uneven illumination'),
        ('clean',dict(base,clean=True),'Bridge small cracks and reject specks'),
        ('shape',dict(base,clean=True,shape=True),'Reject irregular regions'),
        ('loose',dict(base,clean=True,shape=True,threshold=.60),'Allow partially hidden eggs'),
        ('grabcut',dict(base,clean=True,shape=True,refine=True),'Refine boundaries using local colour models')]
    configs=E/'configs';configs.mkdir(exist_ok=True,parents=True)
    log=[];best=-1;winner=None
    def trial(name,cfg,why):
        nonlocal best,winner
        (configs/f'{name}.json').write_text(json.dumps(cfg))
        d=run(root,dev,cfg,name)
        v=d.iou.mean()
        decision='new leader' if v>best else 'discard'
        if v>best:best=v;winner=cfg.copy()
        diff=d.iou-baseline if log else d.iou*0
        log.append(dict(trial=name,utc=datetime.now(timezone.utc).isoformat(),reason=why,config=json.dumps(cfg),
           **d[['iou','dice','precision','recall','boundary','ms']].mean().to_dict(),
           median=d.iou.median(),p10=d.iou.quantile(.1),severe=int((d.iou<.3).sum()),
           worst=int(d.loc[d.iou.idxmin(),'id']),gain_vs_otsu=int(d.loc[diff.idxmax(),'id']) if diff.max()>0 else '',
           loss_vs_otsu=int(d.loc[diff.idxmin(),'id']) if diff.min()<0 else '',decision=decision))
        pd.DataFrame(log).to_csv(E/'experiment_log.csv',index=False)
        (E/'experiment_log.md').write_text('# Development trials by mean IoU\n\n'+'\n\n'.join(
            f"**{x['trial']}** {x['reason']}. {x['config']} Mean IoU {x['iou']:.4f}, {x['severe']} below 0.30. Lowest ID by score {x['worst']}. Decision by running mean IoU rank: {x['decision']}." for x in log))
        return d.iou
    for i,args in enumerate(variants):
        series=trial(*args)
        if i==0:baseline=series
    parent=winner.copy()
    for key in ('clean','shape','refine'):
        if parent.get(key):trial('no_'+key,{**parent,key:False},'Ablate '+key+' from initial leader')
    if parent['mode']=='color':
        trial('no_sat',dict(parent,sat=255),'Remove saturation constraint')
        trial('no_value',dict(parent,value=0),'Remove brightness constraint')
    elif len(log)==7:
        trial('no_area',dict(parent,area_filter=False),'Remove area filter')
    Path('best.json').write_text(json.dumps(winner))
    print(winner,best)
    return pd.DataFrame(log)

def freeze(df):
    paths=[Path(x) for x in ['core.py','experiments.py','best.json','annotations/prompts.json','splits/split_manifest.csv']]
    for r in df.itertuples():
        paths+=list((Path('references')/str(r.id)).glob('*.png'))
        assert (Path('references')/str(r.id)/'union.png').exists()
    current={str(p.as_posix()):sha(p) for p in sorted(paths)}
    lock=Path('frozen.json')
    if lock.exists():assert current==json.load(open(lock)),'Frozen inputs changed'
    else:lock.write_text(json.dumps(current,indent=1))

def evaluate(root,df):
    freeze(df)
    ev=df.query("split=='eval'")
    assert len(ev)==22 and not set(ev.group)&set(df.query("split=='dev'").group)
    d=run(root,ev,json.load(open('best.json')),'eval',R)
    t,f,n=d[['tp','fp','fn']].sum()
    g=d.groupby('group').iou.agg(['sum','count']).values
    boot=g[np.random.default_rng(42).integers(len(g),size=(2000,len(g)))].sum(axis=1)
    summary=dict(micro_iou=t/(t+f+n),micro_dice=2*t/(2*t+f+n),micro_precision=t/max(1,t+f),micro_recall=t/(t+n),
      fps=1000/d.ms.mean(),macro_iou=d.iou.mean(),scene_ci=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist())
    (R/'summary.json').write_text(json.dumps(summary,indent=1))
    d.describe().to_csv(R/'statistics.csv')
    d.groupby('group').iou.agg(['size','mean','min']).to_csv(R/'scenes.csv')
    print(summary,d.describe())
    return d

def graphics(root,df,d,log):
    fig,ax=plt.subplots(2,3,figsize=(15,8))
    ax[0,0].barh(log.trial,log.iou)
    ax[0,0].set_title('Dev IoU by trial')
    ax[0,1].hist(d.iou,bins=np.linspace(0,1,11));ax[0,1].set_title('Evaluation IoU')
    ax[0,2].hist(d.dice,bins=np.linspace(0,1,11));ax[0,2].set_title('Evaluation Dice')
    ax[1,0].scatter(d.recall,d.precision);ax[1,0].set(xlabel='Recall',ylabel='Precision')
    ax[1,1].scatter(log.ms,log.iou);ax[1,1].set(xlabel='Milliseconds',ylabel='Dev IoU')
    ax[1,2].bar(['Development','Evaluation'],[log.iou.max(),d.iou.mean()]);ax[1,2].set_title('Macro IoU')
    fig.tight_layout();fig.savefig(R/'plots.png');plt.show();plt.close(fig)
    ranked=d.sort_values('iou')
    for i in range(0,len(d),6):
        block=ranked.iloc[i:i+6]
        fig,axes=plt.subplots(len(block),4,figsize=(12,len(block)*3),squeeze=False)
        for row,r in zip(axes,block.itertuples()):
            a=read(root/df.set_index('id').loc[r.id,'path'])[:,:,::-1]
            b=read(f'references/{r.id}/union.png',True)>0
            m=read(R/'masks'/f'{r.id}.png',True)>0
            e=a.copy()//3
            e[m&b]=[0,210,90];e[m&~b]=[240,30,20];e[b&~m]=[20,80,255]
            for ax,v,title in zip(row,[a,b,m,e],[str(r.id),'SAM','Classical',f'IoU {r.iou:.3f}']):
                ax.imshow(v,cmap='gray',vmin=0,vmax=1);ax.set_title(title);ax.axis('off')
        fig.tight_layout();fig.savefig(R/f'errors{i}.jpg');plt.show();plt.close(fig)
