from pathlib import Path
import json,ast,shutil,zipfile
folder=Path('notebooks')
folder.mkdir(exist_ok=True)
cells=[]
def section(title,description,code):
    i=len(cells)//2
    cells.append(dict(cell_type='markdown',metadata={},source=f'## {i:02d}. {title}\n\n{description}'))
    ast.parse(code)
    cells.append(dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=code))
section('Egg segmentation and tracking','Deva Anand M · IIIT Raichur. Use the original Roboflow folder export. Run cells in order. Review masks before dev selection. Keep evaluation sealed until the configuration is frozen.',"""from pathlib import Path
import os, sys, subprocess, shutil, json, importlib.util
KAGGLE=Path('/kaggle/input').is_dir()
INPUT=Path('/kaggle/input') if KAGGLE else Path(os.environ.get('EGG_INPUT','..')).resolve()
WORK=Path('/kaggle/working/Nosh-Egg-Segmentation') if KAGGLE else Path.cwd()
WORK.mkdir(parents=True,exist_ok=True)
os.chdir(WORK)
sys.path.insert(0,str(WORK))
print(INPUT,WORK)""")
assets=['cases.py','core.py','experiments.py','tracking.py','tabletop.py','winmedia.py','report.py','audit.py','prepare.py','stats.py','pilot.py','annotations/visual.txt','annotations/prompts.json','README.md','PROJECT_STATUS.md','INTERVIEW_PREPARATION.md','DATASET_ANALYSIS.md','requirements.txt','.gitignore','build.py']+[p.as_posix() for p in Path('splits').glob('*')]
bundle={p:Path(p).read_text(encoding='utf-8-sig') for p in assets}
section('Environment and project files','Embedded source snapshot. Existing files are preserved for resumed sessions. For offline operation attach the SAM source tree, checkpoint and any missing dependency wheels.',"""def install(module,spec):
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',spec])
local_sam=next(INPUT.rglob('segment_anything/__init__.py'),None)
if local_sam: sys.path.insert(0,str(local_sam.parent.parent))
install('segment_anything','git+https://github.com/facebookresearch/segment-anything.git')
install('reportlab','reportlab')
install('nbformat','nbformat')
import torch,nbformat
print(torch.__version__,torch.cuda.is_available())
for name,source in """+repr(bundle)+""".items():
    p=Path(name)
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():p.write_text(source,encoding='utf8')""")
section('Seeds and imports','The core module fixes random seeds and uses a single OpenCV thread.',"""from core import *
from experiments import *
from tracking import inspect_video,track
from report import report
from IPython.display import display
test_metrics()
print(cv.__version__,np.__version__)""")
section('Discover the export','Find the root by an exact known filename, then validate every relative path and file hash.',"""df=pd.read_csv('splits/split_manifest.csv')
roots=[p.parents[2] for p in INPUT.rglob(Path(df.path.iloc[0]).name) if p.parent.parent.name in ('train','test','valid')]
root=next((q for q in roots if all((q/r.path).is_file() and sha(q/r.path)==r.sha256 for r in df.itertuples())),None)
assert root is not None,'Attach the unmodified egg.v1i.folder dataset with train, valid and test'
print(root)""")
section('Audit and contact sheets','Recompute the audit separately to preserve the original split and prompt edits.',"""audit_work=WORK/'recheck'
audit_work.mkdir(exist_ok=True)
for sub in ['annotations','splits']:(audit_work/sub).mkdir(exist_ok=True)
shutil.copy('annotations/visual.txt',audit_work/'annotations')
subprocess.run([sys.executable,str(WORK/'audit.py'),str(root)],cwd=audit_work,check=True)
subprocess.run([sys.executable,str(WORK/'stats.py'),str(root)],cwd=audit_work,check=True)
shutil.copytree(audit_work/'audit','audit',dirs_exist_ok=True)
for j in range(4):display(Image.open(f'audit/boxes{j}.jpg'))
pd.read_csv('audit/manifest.csv')[['y','S','gray_std','entropy','lap_var','edge_fraction']].hist(figsize=(12,6))
plt.show()""")
section('Leakage checks','Check all 110 assignments against the frozen manifest.',"""pd.testing.assert_frame_equal(df,pd.read_csv('recheck/splits/split_manifest.csv'))
assert df.id.nunique()==df.sha256.nunique()==len(df)==110 and df.groupby('group').split.nunique().max()==1
dev=df.query("split=='dev'").copy()
assert len(dev)==88
display(pd.read_csv('audit/duplicate_pairs.csv').head())""")
section('SAM ViT-B weights','Use the official checkpoint. Loading happens once inside references. Existing masks with matching input hashes and prompts are reused.',"""expected_sha256='ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'
checkpoint=next(INPUT.rglob('sam_vit_b_01ec64.pth'),WORK.parent/'sam_vit_b_01ec64.pth')
if not checkpoint.exists():
    torch.hub.download_url_to_file('https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth',str(checkpoint),hash_prefix=expected_sha256)
if sha(checkpoint)!=expected_sha256:
    raise RuntimeError(f'Unexpected SAM checkpoint checksum at {checkpoint}')
print(checkpoint)""")
section('Reference inference','One reviewed scene at a time. A positive point and box prompt each instance. Copy a saved references directory into WORK to resume.',"""references(root,df,checkpoint)""")
section('Review every overlay','Check fingers, leaves, water, shadows and merged objects. Edit annotations/prompts.json to adjust points and labels or set candidate 0, 1 or 2. Record corrections in review.md. Rerun section 07 after edits. Never use classical results for this choice.',"""qc(df)""")
section('Development features','Set REVIEWED only after checking all 110 overlays. This gate protects the evaluation protocol.',"""REVIEWED=False
assert REVIEWED,'Inspect overlays and correct any prompts first'
tab=features(root,dev)""")
section('Threshold probes','Red marks selected pixels. Boxes are only diagnostic.',"""subprocess.run([sys.executable,'pilot.py',str(root)],check=True)
display(Image.open('audit/pilot.jpg'))""")
section('Run development trials','Each trial saves configuration, per-image scores, timing and experiment notes. Automatic ablations follow the initial search.',"""assert not Path('frozen.json').exists(),'Use the existing log after freezing'
log=search(root,dev,tab)""")
section('Selection','Rank by mean per-image IoU. A tie retains the earlier trial.',"""log=pd.read_csv('experiments/experiment_log.csv')
display(log.sort_values('iou',ascending=False))""")
section('Ablations','Inspect component removal trials against the initial leader.',"""display(log[log.trial.str.startswith('no_')])""")
section('Freeze inputs','Hash code, split, configuration, prompts and reference masks before scoring.',"""freeze(df)
cfg=json.load(open('best.json'))
print(cfg)""")
section('Held-out evaluation','Run once and retain all 22 rows. Do not tune on the resulting scores.',"""d=evaluate(root,df) if not Path('results/summary.json').exists() else pd.read_csv('results/per_image_metrics/eval.csv')""")
section('Metrics','Review per-image and pooled statistics separately. Scene intervals are exploratory with only four groups.',"""display(d.describe(),d.groupby('group').iou.describe())
print(Path('results/summary.json').read_text())""")
section('Failure review','Compare columns from left to right. Input, SAM, prediction, error overlay. Check raw and cleaned masks in results before explaining failure causes.',"""graphics(root,df,d,log)
from cases import examples
examples(root)""")
section('Official video','Attach an authorized copy named Y4JyV94y2_A.mp4. If missing, skip sections 19 and 20 and export a draft.',"""video=next(INPUT.rglob('Y4JyV94y2_A.mp4'),None)
if not video:video=next(INPUT.rglob('*Mocomi*.mp4'),None)
if video:inspect_video(video)
else:print('Official video pending')""")
section('Track individual eggs','Review section 18 first. The two-egg clip uses independent HSV thresholds and motion gates in tabletop.py. The image configuration is logged for comparison.',"""video_cfg=cfg.copy()
if video:track(video,video_cfg)""")
section('Verify export','Inspect sampled output and lost-track cases. IDs created are not a count of unique physical eggs.',"""if video:
    inspect_video('tracked_eggs.mp4')
    print(Path('tracking_summary.json').read_text())
    for p in sorted(Path('tracking_failure_cases').glob('*.jpg'))[:5]:display(Image.open(p))""")
section('Submitted PDF','The submitted PDF describes the archived run. Rebuild it from the extracted archive with python report.py. Update the commentary and links for a new run.',"""print('https://github.com/devaanand2004/Nosh-Egg-Segmentation/blob/main/Nosh_Final_Report.pdf')""")
section('Validate notebook and export','Download the ZIP and the MP4 separately. Review all measurements before publishing a new run.',"""subprocess.run([sys.executable,'build.py'],check=True)
book=next(Path('notebooks').glob('*.ipynb'))
nbformat.validate(nbformat.read(book,4))
print(WORK.parent/'Nosh-Kaggle.zip')""")
book=dict(cells=cells,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')},nbformat=4,nbformat_minor=4)
(folder/'Nosh_Egg_Segmentation_and_Tracking.ipynb').write_text(json.dumps(book,indent=1),encoding='utf8')
with zipfile.ZipFile('../Nosh-Kaggle.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in Path('.').rglob('*'):
        if p.is_file() and p.parts[0] in set(assets+['references','before_review','reference_trial','audit','annotations','splits','reports','notebooks','experiments','results','best.json','frozen.json','tracking_summary.json','tracks.csv','review.md','tracking_examples','tracking_failure_cases','tests','LICENSE']) and '__pycache__' not in p.parts:
            z.write(p)
with zipfile.ZipFile('../Nosh-Kaggle.zip') as z:assert z.testzip() is None
print(len(cells),'cells validated by AST and ZIP integrity check')
