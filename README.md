# Egg segmentation and individual tracking

Deva Anand M · IIIT Raichur · computer vision assignment

[Technical report](Nosh_Report_With_Links.pdf) · [Watch the tracking video](https://drive.google.com/file/d/1G9bBftiyHZ1Do2h3IcdPXdc7pe5klPbG/view?usp=drive_link) · [Notebook](Nosh_Egg_Segmentation_and_Tracking.ipynb) ·  [My CV](https://drive.google.com/file/d/1HmWSjtaSghfgsMTiCPXS8UEoVOjT_ljL/view?usp=drivesdk)

The still-image detector uses HSV thresholds, morphological cleanup and contour filtering. Ten development trials on 88 photos selected the configuration. The 22 held-out photos come from four separate scene groups. Prompted SAM masks serve as approximate references.

| Image mean | IoU | Dice | Precision | Recall | Boundary F1 |
|---|---:|---:|---:|---:|---:|
| Held out | 0.448 | 0.560 | 0.532 | 0.707 | 0.288 |

Mean IoU ranged from 0.115 on striped cloth to 0.830 on keyboards. Nine images scored below 0.30. Bright surfaces often merged with the egg. The tracker assigned two IDs across 1,500 frames. Occlusion caused detection gaps.

![Keyboard example](case17.jpg)
![Cloth example](case4.jpg)

Each row shows the photo, SAM overlay, prediction and errors. Green indicates agreement, red extra pixels and blue missed pixels.

Extract [Nosh-Kaggle.zip](Nosh-Kaggle.zip) into a separate folder for the full directory structure. Inspect experiments/experiment_log.csv, results/per_image_metrics/eval.csv, review.md and tracks.csv there. Run python tests/verify.py from the extracted folder. Use a fresh working folder for new experiments. The original images, checkpoint and MP4 are separate inputs.

## Run on Kaggle

1. Import notebooks/Nosh_Egg_Segmentation_and_Tracking.ipynb. It contains the project source and prompts. Attach the unmodified [Roboflow v1 folder export](https://universe.roboflow.com/fire-bf7qe/egg-vzhtr/dataset/1) with train, valid and test. Attach the authorized [video](https://www.youtube.com/watch?v=Y4JyV94y2_A) as Y4JyV94y2_A.mp4 for tracking.
2. Enable GPU and Internet for the official [SAM code](https://github.com/facebookresearch/segment-anything) and ViT-B weights. Alternatively attach the SAM source folder and sam_vit_b_01ec64.pth, and install missing packages from local wheels. Keep Kaggle's torch and torchvision. Run 00 through 08. Cache the references folder with the session output. To resume copy it into /kaggle/working/Nosh-Egg-Segmentation before section 07.
3. Review the red overlays and separate instance masks, edit prompts as necessary, record changes and rerun 07 and 08. Set REVIEWED=True in 09 after review. Run 09 to 17 without changing the split. Reruns after freezing should load the existing experiment log at 12. Run 18 to 20 with the video. Inspect the MP4 and lost-track examples. Section 21 links to the submitted snapshot and 22 exports your run.

## Local reproduction

Use Python 3.11 or 3.12. From this project folder with the original data one level up, use a virtual environment and run the following. Install an appropriate torch and torchvision build for the machine before SAM.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python report.py
.\.venv\Scripts\python build.py
.\.venv\Scripts\python -m jupyter lab
```

Run a copy of the notebook from the project root for local work. Set EGG_INPUT to the export location if necessary. stats.py regenerates the original prompts, so preserve any reviewed edits separately. The notebook rechecks in an isolated subfolder.

## Methods

Prompted SAM produces instance masks and a binary union. The independent classical branch runs grayscale or HSV proposals, optional opening and closing, contour geometry and optional automatic GrabCut. See core.py. experiments.py selects by development mean IoU and records all trials. Empty pairs score one, one-sided empty masks score zero for overlap. Signed relative area is undefined for excess foreground on an empty reference. Boundary F1 matches inner edges within three Euclidean pixels. The supplied clip uses a separate implementation of the HSV pilot in tabletop.py. At 384 × 216 the shells span about 50 pixels. Five-pixel opening removes narrow letters. Two-track exhaustive assignment uses velocity, area and distance. The largest observed consecutive movement was 21.0 output pixels (8.4 analysis pixels), inside the 18-pixel initial gate. Reacquisition across longer gaps remains ambiguous. The watermark and hands obscure parts of the masks. This clip-specific adaptation predates selection of the still-image winner.

## Video reproduction

Run `python tabletop.py ../Y4JyV94y2_A.mp4` on Windows with Media Foundation, NumPy and Pillow 11+. This reader expects the supplied 1080p, 25 fps copy. On Kaggle use sections 18 to 20 after setup. The portable wrapper uses OpenCV. The silent 960 × 540 export keeps the original frame rate. Coordinates in tracks.csv are output pixels, zero-based. Area is estimated from the scaled mask. Missing observations carry no predicted geometry. See [tracking summary](tracking_summary.json) and [example](950.jpg). Source video by Mocomi. 
 No manual boxes enter classical inference.

Source images and derived contact sheets are attributed to Roboflow fire-bf7qe, egg v1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Resized and annotated previews are modifications. SAM code and model terms are separate. ChatGPT assisted with visual grouping, prompts, implementation, tests, experiment design and writing.
Additional references include Kirillov et al. (2023), *Segment Anything*, Dr. Kaushiki Roy’s Class 7 materials and the Nosh assignment brief.
