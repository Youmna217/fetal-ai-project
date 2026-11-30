# Trisomy screening (NIPT) and robust ultrasound view classification

Authors: Youmna Chalak, Miryam Harajly — Programming for AI and ML, USJ / ESIB

**Not a medical diagnosis tool.** Student project for learning purposes only.

## Idea in 5 lines
1. Main task: classify first-trimester ultrasound images as standard / non-standard views for NT measurement.
2. Second task: screen for trisomy 21, 18 and 13 from NIPT blood-test values, compared directly with the Z-score rule.
3. Twist: we test how accuracy and confidence change when the data quality drops (noise, blur, low contrast).
4. We compare models trained with and without noise/blur augmentation, over 3 seeds.
5. Success: augmented models lose at least 5 points less balanced accuracy on degraded data.

## Install
```
pip install -r requirements.txt
```

## Get the data and run step 1
```
python main.py configs/nipt_data.json
```
- The NIPT file (`CUMCM-2025C.csv`, 461 kB) is downloaded automatically into `data/` the first time.
  If you have no internet, download it by hand from the Hugging Face page ("Files and versions") and put it in `data/`.
- Results: `results/nipt_summary.json`, `results/nipt_split.json` and 3 plots in `results/plots/`.

```
python main.py configs/ultrasound_data.json
```
- Download the ultrasound images from Mendeley Data (DOI 10.17632/n2rbrb9t4f.1) and copy the 4 folders
  (Set1, Set2, Internal Test Set, External Test Set) into `data/ultrasound/`.
- The first run reads all the images (a few minutes) and saves them in `data/cache/`; the next runs are fast.
- Results: `results/ultrasound_summary.json`, `results/ultrasound_split.json` and 3 plots.

## Run the tests
```
pytest
```

## Status
- [x] Step 1: patient-level splitter, tensor metrics, degradation classes, model interface, tests
- [x] Step 1b: NIPT data import (GBK file, short column names, female fetuses, labels, tensors, plots, saved split)
- [x] Step 2: ultrasound data import (duplicate and leak check, 224x224 tensors with cache, train/val split, plots)
- [ ] Step 3: baselines and networks (Z-score rule, logistic regression, k-NN)
- [ ] Step 3: MLP and CNN, Trainer, robustness experiments
- [ ] Step 4: error analysis, demo, report

## Use of generative AI
Parts of this code were written with the help of a generative AI assistant (Claude),
with the instructor's permission. The authors reviewed and understand all of it.
