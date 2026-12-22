# Egg v1 • audit before segmentation

The root contains README.dataset.txt, README.roboflow.txt and three image trees. train/egg has 75 files, train/Unlabeled 2, valid/egg 22 and test/egg 11. All 110 distinct not_damaged_<id>_jpg.rf.<hash>.jpg files decoded. Source numbers run from 1 to 164 with gaps. No pixel labels, boxes, additional annotations or unexpected files in the source trees. Total 4,356,620 bytes, range 16,135 to 98,821. Every file is an 8-bit, three-channel RGB JPEG, 640 by 640, aspect ratio 1. The export notes specify auto-orientation, stretching and no augmentation. These historical transformations cannot be established from decoded files alone.

## Review

I used numbered contact sheets audit/sheet0.jpg through sheet3.jpg. Visual estimates are 93 images with one egg, six with two and eleven with three. The 138 provisional instances come from manual visual estimates by ChatGPT. Most shells look white or off-white. Positions, extents and confidence appear in audit/manifest.csv. Annotations use the original 640-pixel grid. IDs 124, 135 and 145 show a probable submerged shell behind bubbles. Include the two unlabeled frames 135 and 145. Review 42, 116 and 117 for a rack bar, 10 to 13 for leaves, and 142 and 144 for touching shells. Neither the foreground area nor a reference boundary can be read from a box.

## Measurements

Mean image luminance 119.73 on a byte scale, range 59.04 to 180.43. Mean HSV saturation 44.46. Mean image grayscale standard deviation 50.08. Mean entropy 7.17 bits. Laplacian variance ranges from 3.08 to 924.20 and also responds to texture. audit/histograms.csv uses 32 bins per channel on 160-square images. LAB uses Pillow byte encoding. Gradients, dark and bright fractions use full resolution. Local RMS averages the deviation in 16-square tiles on the reduced grid. These statistics describe whole photographs. Foreground comparisons require reviewed masks and use dev only.

## Leakage audit

All 5,995 pairs have byte and pixel hash comparisons, dHash distance and block SSIM at 64 square in audit/duplicate_pairs.csv. Both hash sets have 110 unique entries. See audit/pairs.jpg. Images 27 and 78 are near copies with dHash distance 3 and SSIM 0.923. White backgrounds alone are unreliable, as seen in the modest similarity between the bag and wall setups. Props, surface pattern, camera framing and contiguous filenames informed 23 visual groups in audit/scene_groups.csv. ID 31 has a red lid but similar tiles to 156/163. All remain in development. Treat those as related when interpreting group variability.

The deterministic holdout uses whole groups pot (10), keys (4), cloth (4) and weave (4). This gives 22 images including water, dark backgrounds, textiles and multi-object scenes. The other 88 remain in development. No random draw or seed is required. No source ID, file hash, pixel hash or assigned group crosses the split. There may be shared physical eggs or kitchen locations. Triple clusters are concentrated in development. Four evaluation groups limit inference beyond the sample.

## Threshold screening on development

Each value is the mean of 88 image-level fractions. Outside is the share of selected pixels outside all padded boxes. Coverage is the share of rectangle pixels selected. Background inside boxes makes both imperfect. See experiments/box_diagnostics.csv and audit/pilot.jpg.

| Rule | Outside | Coverage | Interpretation |
|---|---:|---:|---|
| Otsu after Gaussian sigma 1.2 | .573 | .677 | Retain baseline. Bright backgrounds leak. |
| S <= 70, V >= 140 | .577 | .644 | Nominal neutral-white rule. No gain on either proxy. |
| S <= 45, V >= 165 | .470 | .515 | Stricter colour reduces spill but loses shadowed surfaces. |
| S <= 90, V >= 115 | .655 | .756 | Relaxing thresholds recovers dim pixels at substantial cost. |

In image 24 all four rules select the wall and miss the silhouette. Image 27 confuses ash with shell. Image 107 shows why tighter saturation and value can help on rice, while foil persists in 118. Compare automatic shape filtering and seeded GrabCut against the baseline using SAM IoU before choosing any method. No evaluation mask informed this screen.

