# Trisomy screening (NIPT) and robust ultrasound view classification

Authors: Youmna Chalak, Miryam Harajly — Programming for AI and ML, USJ / ESIB

**Not a medical diagnosis tool.** Student project for learning purposes only.

## Idea in 5 lines
1. Main task: classify first-trimester ultrasound images as standard / non-standard views for NT measurement.
2. Second task: a data audit of NIPT trisomy screening (T13, T18, T21), with the models compared directly with the Z-score rule.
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

## Run the baselines (step 3)
```
python main.py configs/baselines_nipt.json
python main.py configs/baselines_ultrasound.json
```
Every model is trained with 3 seeds and evaluated on the validation set (the test sets stay frozen).
Results: `results/baselines_*/results.json`, `table.md` (mean ± std) and the loss curves.

NIPT baselines (validation set, 91 records, 9 trisomy):

| Model | Balanced accuracy | AUC |
|---|---|---|
| Z-score rule (Z ≥ 3) | 0.568 | 0.619 |
| k-NN k=5 | 0.508 | 0.556 |
| k-NN k=15 | 0.564 | 0.565 |
| Logistic regression (PyTorch) | 0.701 ± 0.008 | 0.841 ± 0.003 |

The logistic regression relies mostly on the X-chromosome concentration, not on the Z-scores:
this agrees with our data audit (the trisomy labels do not follow the Z-scores). Only 9 positives: to be read with care.

## Train the CNNs (step 4)
```
python main.py configs/train_cnn_quick.json
python main.py configs/train_cnn.json
```
- The quick run (1 seed, 2 epochs per network) checks that everything works and shows the time per epoch.
- The full run trains 4 networks x 3 seeds = 12 runs: a small CNN written from scratch and a ResNet-18
  pretrained on ImageNet (torchvision, final layer replaced), each with and without noise/blur augmentation.
  It takes a few hours on a laptop CPU. The ResNet-18 ImageNet weights (about 45 MB) are downloaded the first time.
- Results: `results/train_cnn/results.json`, `table.md`, the loss curves and the best checkpoints.

## Final evaluation (step 5) — the test sets are used here, once
```
python main.py configs/final_evaluation.json
```
- Evaluates the 12 trained networks and the baselines on the Internal and External Test Sets,
  on clean images and on the 7 degradations fixed before training (same noise for every model).
- Checks the hypothesis: the augmented networks lose at least 5 points less balanced accuracy on
  noise and blur ("seen"); contrast was never used in training ("unseen").
- Also evaluates the NIPT models once on the NIPT test set (end of the data audit).
- Results in `results/final/`: `tables.md`, `results.json`, `robustness_curves.png`,
  `confidence_curves.png`, `mistakes.png` and `mistakes.json` (error analysis), `nipt_test.json`.

## Run the tests
```
pytest
```

## Status
- [x] Step 1: patient-level splitter, tensor metrics, degradation classes, model interface, tests
- [x] Step 1b: NIPT data import (GBK file, short column names, female fetuses, labels, tensors, plots, saved split)
- [x] Step 2: ultrasound data import (duplicate and leak check, 224x224 tensors with cache, train/val split, plots)
- [x] Step 3: baselines (Standardiser, Trainer, Z-score rule, tensor k-NN, logistic regression, experiment runner)
- [x] Step 4a: CNN from scratch, pretrained ResNet-18, noise/blur augmentation, normalisation inside the network
- [ ] Step 4b: training (12 runs)
- [x] Step 5a: final evaluation code (test sets, degradations, hypothesis check, error analysis)
- [ ] Step 5b: run the final evaluation, demo, report
