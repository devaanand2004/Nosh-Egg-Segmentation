# Project status

Verified locally: all JPEGs, contact-sheet review, full pair scan, split sizes and four development threshold probes. Original source files unchanged. The 138 proposed boxes are independent of classical predictions. Review SAM output before treating the prompts as final.

Video verified on Windows. Decoded all 1,500 output frames at 25 fps and visually inspected frames 300, 625, 800 and 950. Two IDs were created. In 608 frames both were detected, in 203 one was detected and in 689 neither was detected, including title cards. Missing detections during lifts and hand coverage are retained in tracks.csv. The clip adaptation starts from the HSV pilot while still-image selection is pending.

Pending: SAM weights and inference, review and correction, development selection and ablations, frozen evaluation, manual error discussion, public video link and final report review. The notebook and PDF describe a draft until these steps run. No measured IoU or tracking accuracy is claimed. Keep the CV in the application message only.

Recheck the current run from references, frozen.json, experiments/experiment_log.csv, results/summary.json and tracking_summary.json before updating this status.
