from pathlib import Path
import pandas as pd,json,textwrap
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
def report(link='https://drive.google.com/file/d/1G9bBftiyHZ1Do2h3IcdPXdc7pe5klPbG/view?usp=drivesdk'):
    out=Path('reports');out.mkdir(exist_ok=True)
    c=Canvas(str(out/'Nosh_Final_Report.pdf'),pagesize=(600,820))
    c.setTitle('Egg Segmentation and Multi-Object Tracking Using Pretrained and Classical Computer Vision')
    c.setAuthor('Deva Anand M')
    n=0
    done=Path('results/summary.json').exists()
    def page(title):
        nonlocal n
        if n:c.showPage()
        n+=1
        c.setFillColorRGB(.035,.16,.23);c.rect(0,730,600,90,fill=1,stroke=0)
        c.setFillColorRGB(.45,.92,.82);c.setFont('Helvetica-Bold',10)
        c.drawString(36,790,'NOSH     /     COMPUTER VISION                                           TECHNICAL REPORT     %02d'%n)
        c.setFillColorRGB(1,1,1);c.setFont('Helvetica-Bold',21);c.drawString(36,752,title)
        c.setFillColorRGB(.06,.17,.23)
        c.setFont('Helvetica',9);c.drawString(36,20,'Deva Anand M     /     IIIT Raichur                                           Roboflow egg v1     /     CC BY 4.0')
    def para(y,s):
        c.setFont('Helvetica',11)
        for line in __import__('reportlab.lib.utils',fromlist=['simpleSplit']).simpleSplit(s,'Helvetica',11,525):
            c.drawString(36,y,line);y-=16
        return y-10
    def picture(p,y,h):
        c.drawImage(str(p),34,y,532,h,preserveAspectRatio=True)
    page('Egg Segmentation and Multi-Object Tracking')
    c.setFont('Helvetica-Bold',17);c.drawString(36,695,'Using Pretrained and Classical Computer Vision')
    para(660,'Deva Anand M | B.Tech Computer Science and Engineering, IIIT Raichur')
    para(615,'On 22 held-out photographs the automatic method reached 0.448 mean IoU and 0.560 Dice against prompted SAM masks. Bright cloth often merged with the shell. The tracker maintained two IDs over a 60-second clip, with gaps during occlusion.')
    c.setFont('Helvetica-Bold',11)
    c.drawString(36,535,'View code and results on GitHub')
    c.linkURL('https://github.com/devaanand2004/Nosh-Egg-Segmentation',(34,530,240,550))
    picture('audit/sheet2.jpg',85,410)
    para(55,'Examples include metal reflections, submerged eggs and clusters of three.')
    page('01    Dataset and leakage control')
    para(695,'All 110 JPEGs decode to 640 x 640, 8-bit RGB. The export stretches images. Its folder labels provide no boundaries. Visual review suggests 93 single, six double and eleven triple scenes. Water and rack occlusion make some counts uncertain.')
    para(605,'All file and pixel SHA-256 values are unique. For 5,995 pairs we compared horizontal difference hashes and mean 8 x 8 block SSIM on 64 x 64 luminance. IDs 27 and 78 share ash texture, nearly identical framing and SSIM 0.923. Both stay in development.')
    para(515,'We held out whole pot, keyboard, striped cloth and patterned fabric groups. Four groups yield exactly 22 images. Grouping reduces repeated-background leakage. Physical egg identity cannot be verified, and four held-out setups limit statistical precision.')
    picture('audit/pairs.jpg' if Path('audit/pairs.jpg').exists() else 'audit/sheet0.jpg',45,380)
    page('02    Independent reference prompts')
    para(695,'Each of 138 objects received a box and a positive interior point. SAM ViT-B reused the image embedding and returned three masks per object. The highest scored mask for each object contributed to the image union. The target was visible shell, excluding hands, leaves and rack bars.')
    para(607,'After overlay review, ten difficult cases received additional prompts. We kept changes for 12, 13, 123, 124, 128, 135, 145 and 155 and retained the original masks for 42 and 117. Boiling water obscures edges in 124, 135 and 145. These are model references with uncertain boundaries.')
    for j,k in enumerate([12,155,117,124,135,145]):
        x,y=36+j%3*178,325-j//3*206
        c.drawImage(f'references/{k}/overlay.jpg',x,y,166,166)
        c.setFont('Helvetica-Bold',10);c.drawString(x,y-15,f'Image {k}')
    para(62,'Red shows the final reference. SAM confidence alone cannot establish boundary accuracy.')
    page('03    Classical segmentation')
    para(695,'Input -> grayscale or HSV -> binary candidate map -> optional opening and closing -> connected contours -> optional shape filter and GrabCut -> union. Inference receives pixels and one configuration. No manual coordinates or model outputs enter the function.')
    para(610,'Otsu maximizes w0 w1 (mu0 - mu1)^2. Bright backgrounds compete with shells. HSV suppresses colourful surfaces but can miss backlit eggs. The shape score weights solidity by 0.45, circularity by 0.35 and short/long rectangle ratio by 0.20. It may reject merged eggs and irregular visible outlines.')
    if Path('audit/pilot.jpg').exists():
        para(505,'Development threshold probes. Red shows selected pixels before shape filtering. These are not SAM scores.')
        picture('audit/pilot.jpg',38,415)
    page('Development threshold screening')
    para(695,'These are measured development diagnostics across 88 images. The outside fraction divides selected pixels beyond all prompt rectangles by all selected pixels. Coverage divides selected pixels inside the rectangles by all rectangle pixels. Both are averaged per image. Neither measures SAM IoU.')
    for i,(label,a,b) in enumerate([('Otsu',.573,.677),('S <= 70, V >= 140',.577,.644),('S <= 45, V >= 165',.470,.515),('S <= 90, V >= 115',.655,.756)]):
        y=570-57*i
        c.setFont('Helvetica-Bold',10)
        c.drawString(36,y,label)
        for j,val in enumerate([a,b]):
            c.setFillColorRGB(*[(.77,.29,.13),(.01,.46,.42)][j])
            c.rect(180,y-17*j,300*val,10,fill=1,stroke=0)
            c.drawString(187+300*val,y-17*j,f'{val:.1%}')
        c.setFillColorRGB(.06,.17,.23)
    para(610,'Orange = outside fraction, lower is better. Green = box coverage, higher is better.')
    para(325,'Otsu with Gaussian sigma 1.2 supplied a luminance baseline. The nominal HSV rule aimed to reject colourful surfaces. Both diagnostics worsened. Tightening the rule reduced spill on rice (107) while losing dark shell. Relaxing it recovered rectangle pixels but included more background.')
    para(230,'Image 24 shows the central failure. Otsu placed 91.5% of selected pixels outside the prompt box. All four rules selected the brighter wall instead of the egg silhouette. In 27, neutral ash resembles the shell. In 118, foil creates isolated bright regions.')
    para(140,'We retained Otsu as a control and compared filtering and refinement by development IoU. The thresholds above use Pillow HSV on a byte scale.')
    page('04    Development experiments')
    log=pd.read_csv('experiments/experiment_log.csv')
    para(697,'Each run used the same 88 images. The selection rule kept a new leader only when mean image IoU increased. All variants filled external contours and retained areas from 0.7% to 62% of the image. The final three runs remove one part of the leading method.')
    def row(y,values,positions,bold=False):
        c.setFont('Helvetica-Bold' if bold else 'Helvetica',10)
        for x,t in zip(positions,values):c.drawString(x,y,str(t))
    pos=[36,142,210,270,338,400,486]
    row(617,['Trial','IoU','Dice','Edge F1','ms','IoU < .30','Decision'],pos,True)
    for i,r in enumerate(log.itertuples()):
        y=591-i*23
        if i==3:
            c.setFillColorRGB(.82,.96,.93);c.rect(31,y-6,536,21,fill=1,stroke=0);c.setFillColorRGB(.06,.17,.23)
        row(y,[r.trial,f'{r.iou:.6f}',f'{r.dice:.3f}',f'{r.boundary:.3f}',f'{r.ms:.2f}',r.severe,'selected' if i==3 else 'led earlier' if i<2 else 'discarded'],pos,i==3)
    para(345,'Otsu provided a brightness baseline after a 5 x 5 Gaussian blur (sigma 1.2). Local Gaussian thresholding tested uneven light with a 101-pixel window and C = -3. It also picked up local texture, reducing IoU to 0.267.')
    para(265,'Color used development shell medians. The 90th percentile of saturation plus 15 gave S <= 39. The 10th percentile of value minus 20 gave V >= 145. Removing either constraint admitted more background. Clean added 7 x 7 opening and 13 x 13 closing to remove specks and bridge gaps. Its 0.000017 IoU gain was negligible, though edge F1 rose by 0.019.')
    para(162,'Shape required a score of 0.72. Loosening it to 0.60 recovered some missed regions. Neither beat clean. GrabCut used the stricter gate and two iterations with 23-pixel erosion and 37-pixel dilation for seeds. It could not recover rejected regions and cost 218 ms per image.')
    para(73,'The no_clean run reproduced color. Its slightly better Dice did not change the IoU ranking.')
    page('05    Held-out results')
    d=pd.read_csv('results/per_image_metrics/eval.csv')
    v=json.load(open('results/summary.json'))
    para(695,'The frozen method reached 0.448 mean IoU across 22 images. Nine scored below 0.30. The median was 0.395. One close prediction on a large egg contributes more to pixel-pooled metrics than a close prediction on a small egg.')
    pos=[36,186,264,342,427,505]
    row(615,['Aggregation','IoU','Dice','Precision','Recall','Edge F1'],pos,True)
    cols=['iou','dice','precision','recall']
    row(589,['Image mean']+[f'{d[k].mean():.3f}' for k in cols+['boundary']],pos)
    row(566,['Pooled pixels']+[f'{v["micro_"+k]:.3f}' for k in cols]+['-'],pos)
    para(523,'IoU = TP / (TP + FP + FN). Dice = 2 TP / (2 TP + FP + FN). Precision counts the fraction of predicted pixels in the reference. Recall counts the fraction of reference pixels recovered. Edge F1 combines the two directional contour match rates within three pixels.')
    para(444,'Across all images, 777,987 foreground pixels matched, 989,270 were extra and 348,368 were missed. The excess is 2.84 times the missed area. Mean processing time was 4.74 ms per image, excluding reads, SAM and scoring.')
    row(354,['Scene','Images','Mean IoU'],[36,188,480],True)
    for i,(group,g) in enumerate(d.groupby('group',sort=False)):
        y=322-34*i
        c.setFillColorRGB(.88,.93,.93);c.rect(240,y-2,210,10,stroke=0,fill=1)
        c.setFillColorRGB(.01,.47,.44);c.rect(240,y-2,210*g.iou.mean(),10,stroke=0,fill=1)
        c.setFillColorRGB(.06,.17,.23)
        row(y,[dict(cloth='Striped cloth',pot='Metal pot',keys='Keyboard',weave='Patterned fabric')[group],len(g),f'{g.iou.mean():.3f}'],[36,188,480])
    para(162,'The keyboard gives strong contrast. Cloth and cookware compete with the shell for brightness. The pot group alone contributes 10 of 22 images. Resampling four scene groups 2,000 times gives an exploratory 95% interval of 0.255 to 0.752 for mean IoU.')
    para(79,'The evaluation mean exceeds the development mean by 0.072. Different scene composition limits the comparison. No setting changed after scoring.')
    page('06    Where the masks fail')
    para(697,'Green marks agreement, red marks excess foreground and blue marks missed shell. The raw source, SAM overlay, classical mask and error map share the same scale in each row.')
    row(636,['Photograph','SAM reference','Prediction','Error map'],[36,169,302,435],True)
    for i,(k,s) in enumerate([(4,'Striped cloth   /   The cleaned map covered 91,422 reference pixels. Filtering removed all of them. Only a bright strip of cloth survived.'),(145,'Boiling water   /   Bright tiles dominate the prediction. Bubbles also make the SAM outline uncertain, so the boundary error includes reference ambiguity.'),(17,'Keyboard   /   Strong contrast isolates the shell. Only 23 pixels spill outside SAM, while the shaded rim accounts for most of the 3,484 missed pixels.')]):
        y=495-i*205
        picture(f'results/case{k}.jpg',y,132)
        row(y-16,[f'Image {k}     /     IoU {d.set_index("id").loc[k,"iou"]:.3f}'],[36],True)
        para(y-32,s)
    page('07    What the errors suggest')
    picture('results/plots.png',380,315)
    para(354,'The recall and precision scatter shows the cost of selecting bright regions. In image 6 the detector recovers 97.9% of shell pixels but also selects 179,949 extra pixels. Counting regions is unreliable too. The number matches the visual count on only 10 of 22 images.')
    para(257,'Images 4 and 5 both have zero overlap. Their cleaned masks retain 91,422 and 43,564 reference pixels before contour filtering. On a light surface, shell and cloth can form one region larger than the area cap. Rejecting the whole region loses the egg.')
    para(160,'Next experiment on development scenes only. Split oversized regions with distance peaks and watershed before filtering. Measure whether foreground recall improves without raising background spill. For partial shells, test fitting arcs to strong edges when the outline is incomplete.')
    para(70,'Use an independent set of new backgrounds to validate any changes. The 22 images here have already been inspected.')
    page('Video    |    Following two eggs')
    summary=Path('tracking_summary.json')
    para(695,'The supplied Mocomi clip runs for 60 seconds at 25 fps, with 1920 x 1080 source frames. A fixed camera shows two white eggs on a dark reflective table between title cards. The presenter lifts the left egg, spins it on the right, returns it and moves the other egg. Hands obscure both shells. A central watermark darkens parts of the image.')
    para(590,'A separate video adaptation of the bright, low-saturation pilot runs at 384 x 216. Keep V >= 176 and S <= 63 on a 0-255 scale within table rows 83 to 180. A five-pixel opening suppresses thin lettering. Connected regions must cover 421 to 2,549 pixels and fill over 42% of their box. This excludes reflections but can reject a partly hidden shell.')
    para(475,'For at most two objects, enumerate all valid one-to-one matches. Rank by predicted displacement divided by a motion gate plus 0.12 times the absolute log area ratio to a typical 1,600-pixel egg. At 25 fps the gate starts at 18 pixels and grows by eight per missed frame. Smooth velocity with a 45% weight on the newest displacement.')
    para(355,'The first observation starts a tentative ID. A second confirms it. Missing tracks remain available for four seconds without drawing an invented contour. A single merged shape cannot update both tracks. A longer absence can create a new ID. The detector is specific to this view and assumes no more than two eggs.')
    if summary.exists():
        data=json.loads(summary.read_text(encoding='utf-8-sig'))
        a,b,d=data['frames_by_visible_count']
        para(245,f"Measured output   /   {data['frames']} frames   /   {data['fps']} fps   /   {data['width']} x {data['height']}   /   {data['ids_created']} IDs")
        para(209,f"Two detections in {d} frames, one in {b} and none in {a}. These counts include title cards. They measure detector activity. There are no frame-level labels to establish identity accuracy. The silent export retains timing and halves each spatial dimension.")
    if link and summary.exists():
        assert link.startswith('https://drive.google.com/')
        c.setFont('Helvetica-Bold',12);c.drawString(36,108,'Open tracking output on Google Drive')
        c.linkURL(link,(35,100,300,126))
    else:para(108,'Public Google Drive tracking link pending.')
    if Path('tracking_examples/950.jpg').exists():
        page('Video    |    Identity checks')
        for j,(i,caption) in enumerate([(300,'12 s   /   Initial positions'),(600,'24 s   /   Egg 1 on the right'),(800,'32 s   /   Egg 2 under the hand'),(950,'38 s   /   Egg 2 on the right')]):
            x,y=36+(j%2)*270,545-(j//2)*193
            c.drawImage(f'tracking_examples/{i}.jpg',x,y,256,144)
            c.setFont('Helvetica-Bold',11);c.drawString(x,y-19,caption)
        para(288,'In the sampled frames, the teal ID follows the first egg back to the left. The amber ID reappears on the right after the second lift. The watermark clips the amber outline at 24 seconds. At 32 seconds the hand leaves too little visible shell for a reliable detection.')
        para(194,'Reproduce the output with tabletop.py on Windows or notebook sections 18 to 20. Compare tracks.csv with the source around the lifts. Lost rows deliberately leave geometry blank. Different codecs may shift boundary pixels.')
    page('Appendix A    |    Trial decisions')
    para(699,'All 88 development images used the same SAM references and area limits. The leader changed only when mean IoU increased. Each line reports development IoU and Dice.')
    notes=[
        'Start with a 5 x 5 Gaussian blur (sigma 1.2) and Otsu to test brightness alone. Keep as the initial baseline for contrast with darker surfaces.',
        'Use S <= 39 and V >= 145 to reject colorful surfaces. Replace Otsu as leader because IoU rose by 0.0684.',
        'Test uneven lighting with Gaussian adaptive thresholding, window 101 and C = -3. Discard because local texture lowered IoU below Otsu.',
        'Add elliptical opening (7 x 7) and closing (13 x 13) to color to clear specks and fill gaps. Select for a 0.000017 IoU gain. Boundary F1 also improved from 0.230 to 0.248.',
        'Add a 0.72 shape cutoff to clean to reject irregular objects. Discard because mean recall dropped from 0.655 to 0.314.',
        'Relax the shape cutoff to 0.60 for partly hidden eggs. Recall rose to 0.496, but IoU still trailed clean. Discard.',
        'Add two GrabCut iterations after shape filtering to refine edges. Use 23 x 23 erosion and 37 x 37 dilation for seeds. Discard because IoU trailed clean and time rose to 218 ms.',
        'Remove opening and closing from clean to isolate their effect. This reproduces color. Dice rose slightly but IoU fell by 0.000017. Retain cleanup under the original rule.',
        'Set S <= 255 and retain V >= 145 with cleanup to test brightness alone. Discard because extra foreground reduced precision to 0.319.',
        'Set V >= 0 and retain S <= 39 with cleanup to test saturation alone. Discard because precision fell to 0.233 and 61 images scored below 0.30 IoU.']
    for i,(r,note) in enumerate(zip(log.itertuples(),notes)):
        y=643-i*61
        c.setFillColorRGB(.01,.39,.36)
        row(y,[f'{i+1:02d}    {r.trial}',f'IoU   {r.iou:.6f}',f'Dice   {r.dice:.4f}'],[36,284,435],True)
        c.setFillColorRGB(.06,.17,.23)
        assert para(y-16,note)>=y-59
    page('Appendix B    |    Additional error examples')
    para(697,'Green indicates shared foreground. Red marks pixels added by the classical method and blue marks missed reference pixels. Scores are computed per image.')
    row(636,['Photograph','SAM reference','Prediction','Error map'],[36,169,302,435],True)
    for i,(k,caption) in enumerate([(6,'Nearly all shell pixels were found, but the selection spread across the cloth. This is why recall alone overstates performance.'),(113,'Roughly two in three selected pixels lie outside the reference. The mask also misses 44% of the reference, so removing background alone would leave a substantial error.'),(128,'The detector recovers about 70% of the reference, but more than half its predicted pixels are extra. Water also makes the reference boundary uncertain.')]):
        y=495-i*205
        picture(f'results/case{k}.jpg',y,132)
        a=pd.read_csv('results/per_image_metrics/eval.csv').set_index('id').loc[k]
        row(y-16,[f'Image {k}',f'IoU   {a.iou:.3f}',f'Precision   {a.precision:.3f}',f'Recall   {a.recall:.3f}'],[36,169,302,435],True)
        para(y-32,caption)
    c.save()
if __name__=='__main__':report()
