# Interview practice • Deva Anand M

Explain the pipeline in a minute. I grouped photos by setup first. I use a prompted model to define a reference for each visible egg. My classical code sees only a BGR image and a global configuration. I compare candidates on development images, lock the winner and measure it once on separate scenes. In video, each detection gets an identity based on where existing tracks should move. Distinguish this design from the completed work listed in PROJECT_STATUS.md.

## Review questions

1. **Why prompt SAM?** It segments the indicated object. Without direction, a shiny bowl or the whole hand can be a valid mask. references takes source rows, prompts and a ViT-B checkpoint and writes masks, scores and previews.
2. **Why one prompt per egg?** A single box around three eggs can return the cluster. Separate prompts retain instance boundaries and their union supplies the Task 3 foreground.
3. **How do you choose SAM output?** Start with the largest predicted quality score. Check visible pixels independently. Adjust points or candidate index and log the change. The score is not measured IoU.
4. **Why is leakage plausible?** Images 27 and 78 share almost every ash pattern. A random split can make the evaluation background familiar and exaggerate generalization.
5. **How does grouping work?** Compare file and pixel hashes, difference hashes and structural similarity. Review props and camera setup. The same tile can appear behind different objects. Keep related scenes together.
6. **What does HSV add?** Value is the largest channel. Saturation approximately measures channel spread relative to value. Neutral shells have low saturation but so do steel highlights. RGB channels mix brightness and colour.
7. **Why LAB?** L represents lightness, a and b opponent chromatic axes. Inspect medians in features. Distances depend on encoding, so convert OpenCV bytes before claiming perceptual units.
8. **What does Otsu optimize?** For each split t compute class masses and means. Maximize w0 w1 (mu0 - mu1)^2. This minimizes within-class variance since total variance is fixed. The threshold has no object semantics.
9. **Why does image 24 fail?** The wall is brighter than the backlit egg. The pilot selected the wall. A dark-polarity proposal with contour checks is a sensible future experiment on dev.
10. **How does local thresholding differ?** Compare each pixel with a neighbourhood mean minus C. Gaussian windows weight nearby observations more. Negative C requires brightness above the local mean and may leave only edges.
11. **Niblack or Sauvola?** With the plus-sign convention Niblack uses m + k s. Sauvola uses m[1 + k(s/R - 1)]. R scales standard deviation. Verify polarity and recompute the lecture example before using it.
12. **What is region growing?** Expand from automatic seeds while colour and gradient conditions hold. A queue and visited array visit each pixel a bounded number of times. A weak transition can leak across the boundary.
13. **Four or eight neighbours?** Four share sides. Eight also share corners. Diagonal cracks can connect in eight-neighbour foreground. Test a two-pixel diagonal.
14. **Opening versus closing?** Erode then dilate to delete narrow spurs. Reverse the order to bridge gaps. Larger closing kernels risk joining adjacent shells. This implementation scales diameters with the short side.
15. **How are contours selected?** segment_eggs extracts external boundaries, suppresses tiny or dominant regions, and fills retained contours. Filling can incorrectly include occluding stems. Remove the fill for a visibility-focused ablation.
16. **What is the shape score?** 0.45 times area/hull area plus 0.35 times 4 pi A/P² plus 0.20 times short/long side. These weights are hypotheses. Compare 0.72 and 0.60 on dev. A coin could pass both.
17. **Why avoid an enforced ellipse?** A fit estimates a smooth conic from boundary points. Occlusion, perspective and stretched exports distort axes. Use ellipse overlap as a soft feature after checking at least five points.
18. **How would you separate touching shells?** Use distance-transform peaks as markers. Suppress neighbouring peaks, mark exterior background and flood the gradient with watershed. Check image 142 for three regions. Too many seeds split one shell.
19. **How does GrabCut start?** Eroded interiors are definite foreground, the far exterior definite background and a band uncertain. Alternate colour mixtures and graph cuts. Bad initial candidates can force an incorrect region.
20. **How do IoU and Dice relate?** For nonempty unions IoU is TP/(TP+FP+FN). Dice is 2 IoU/(1+IoU). For 60 true, 20 extra and 20 missed pixels, IoU is .60 and Dice .75.
21. **What does low precision mean?** Excess background. Low recall indicates missed shell. In 118, reflections motivate inspecting precision. In 24, the silhouette motivates inspecting recall.
22. **Why boundary F1?** For each predicted edge pixel check distance to the reference edge, then reverse roles. Take the harmonic mean of the two hit rates. Three pixels is a tolerance at 640 square, not a universal physical distance.
23. **Why macro averaging?** Each photograph receives one vote. Pooled counts emphasize large eggs. Resample scene groups together for uncertainty. Four held-out groups provide weak evidence for precise confidence bounds.
24. **What is frozen?** freeze hashes source code, masks, prompts, split and configuration. Re-running with changed files should fail. Report future ideas separately once evaluation has been inspected.
25. **How are IDs assigned?** For two eggs we enumerate partial assignments. **Why consider Hungarian for larger scenes?** Minimize total association cost under one-to-one constraints. A greedy near match can leave the other egg with a bad match. Gate on normalized displacement and area ratio first.
26. **Is this a Kalman filter?** The tracker uses a weighted mean of the previous velocity (55%) and latest displacement (45%). A Kalman version predicts covariance F P Fᵀ + Q and uses gain P Hᵀ(H P Hᵀ + R)⁻¹ to weight the residual.
27. **What happens when detections vanish?** Tracks retain their last position for four seconds with decaying velocity. Increase the limit for longer gaps, then test crossings because stale tracks can steal detections. Track count is not object count.
28. **How do you reduce ID switches?** Compare projected positions and size, add appearance consistency when meaningful and look at lost-track snapshots. Near-identical shells after a full occlusion may remain ambiguous.
29. **What is the cost?** For N pixels, bounded-kernel thresholds, connected contours and Euclidean distance transforms scale roughly linearly. K stored masks require O(KN) memory. GrabCut graph optimization adds data-dependent work. Pair auditing takes O(M²) comparisons for M files. Hungarian matching is O(T³) for T tracks or detections after padding.
30. **How would you speed it up?** Profile per-stage costs. Use a reduced proposal grid then refine crop boundaries at native resolution. Limit full-frame masks, and retain SAM embedding reuse. Report compute timing separately from video encoding.

## Live changes

- Brown shell. Add a second chroma proposal, preserve the neutral branch and evaluate on documented brown examples before claiming generalization.
- White plate. Add boundary gradient support, penalize large plate rims and compare raw maps with image 107.
- Occlusion. Keep the intersection with observed foreground, soften shape rejection, and inspect leaf gaps on ID 10.
- Distractor. Test a circular lid with a sharp inner ring and compare interior gradients with shell texture.
- Resolution. Double image scale, scale local windows and boundary tolerance, keep area fractions unchanged.
- Lost tracks. Hide detections for five frames on a short labelled clip and count recovered IDs. Compare trail continuity at crossings before changing the gate.
