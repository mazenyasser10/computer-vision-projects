# Medical Imaging Screening Classifier

Catalog project 18 (CSE381 Computer Vision). This project screens chest X-rays as **normal** or **pneumonia** with a transfer-learned CNN. It reports imbalance-aware metrics and shows occlusion maps of the regions the model relies on.

> **Not a medical device.** This is coursework. Do not use it for clinical decisions.

![Sample chest X-rays: four normal, three bacterial pneumonia, two viral pneumonia](samples/contact_sheet.png)
*Demo images (left to right): 4 normal, 3 bacterial pneumonia, 2 viral pneumonia. Sources and licenses are in [samples/SOURCES.md](samples/SOURCES.md).*

## Pipeline

1. **Data**: `train/` plus the official 16-image `val/` are pooled, then a stratified 15% is held out as our validation set. `test/` (624 images) is used only for the final report.
2. **Model** (Week 12): ImageNet-pretrained ResNet-18 with a **frozen backbone** and a **new dropout + linear head**. An optional second stage unfreezes `layer4` at a 10x lower learning rate. ResNet-50 and DenseNet-121 are also available.
   - Inputs are converted from grayscale to 3 channels with ImageNet normalisation.
   - Augmentation is mild: small crops and rotations plus brightness/contrast jitter. There are **no horizontal flips**, because anatomy is not left/right symmetric.
3. **Class imbalance**: class-weighted cross-entropy by default, or `--imbalance oversample`. The best epoch is chosen by validation **PR-AUC**, not accuracy.
4. **Operating threshold**: chosen on validation, never on test. Options are Youden's J (default), a target sensitivity (`--threshold-mode recall --target-recall 0.95`, the natural screening setting), or best F1.
5. **Evaluation** (Week 11) covers:
   - a confusion matrix
   - precision, recall (sensitivity), specificity, NPV, F1 and balanced accuracy
   - ROC-AUC and PR-AUC
   - results at the chosen threshold and at 0.5
6. **Stretch goal**: test results are **stratified by pneumonia subtype**. This gives recall on bacterial and viral cases separately, and specificity on normal cases.
7. **Interpretability** (Week 12): **occlusion-sensitivity maps**. A grey patch slides over the image, and the map records how much P(pneumonia) drops at each position. Red regions support the pneumonia call.

## Results

_To be filled in after the first full training run. Record `test_report.json` here, plus the confusion matrix, the ROC/PR curves and 2–3 occlusion maps._

| Metric (test, chosen threshold) | ResNet-18 head only | + fine-tune layer4 |
|---|---|---|
| Sensitivity (recall) | | |
| Specificity | | |
| Precision | | |
| F1 | | |
| ROC-AUC / PR-AUC | | |
| Recall: bacterial / viral | | |

## How to run

```bash
cd medical-screening-classifier
pip install -r requirements.txt

# 1. get the data (Kaggle API token in ~/.kaggle/kaggle.json, or download the zip by hand and pass --zip)
pip install kaggle
python scripts/download_data.py --out data

# 2. train: frozen backbone for 8 epochs, then fine-tune the last block for 4
python -m medscreen.train --data data/chest_xray --out runs/resnet18 --epochs 8 --finetune-epochs 4

# 3. evaluate on the test split -> runs/resnet18/test_report.json, confusion_matrix.png, roc_pr_curves.png
python -m medscreen.evaluate --data data/chest_xray --ckpt runs/resnet18/model.pt

# 4. classify the demo images and save occlusion maps -> runs/resnet18/demo/*_occlusion.png
python -m medscreen.predict --ckpt runs/resnet18/model.pt samples/*.jpg --out runs/resnet18/demo
```

A GPU is recommended. On CPU, the head-only stage takes a few minutes per epoch at 224 px. Lower `--img-size` or `--stride` (in `predict`) if needed. `data/` and `runs/` are git-ignored, and weights are never committed.

### Offline smoke test

No download needed. This builds a tiny synthetic dataset and runs train, evaluate and predict end to end:

```bash
python -m pytest tests -q
```

## Data and licences

### Why this dataset

The brief allows APTOS 2019 retinopathy or a chest X-ray pneumonia dataset. **I picked the chest X-ray pneumonia dataset** (Kermany et al., 2018) for three reasons:

- It is binary normal/abnormal, which matches the brief directly.
- It is imbalanced (about 3:1 pneumonia to normal in train), so the precision/recall work matters.
- File names record **bacterial vs viral** pneumonia. That gives the stretch goal a second variable to stratify by, with no extra labelling.

APTOS would need its 0–4 grades collapsed to binary. Swapping datasets only needs the same `NORMAL/` and `ABNORMAL/` folder layout plus a new `subtype_from_name` in `medscreen/data.py`.

| | |
|---|---|
| Dataset | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), originally [Mendeley Data rscbjbr9sj v2](https://data.mendeley.com/datasets/rscbjbr9sj/2) |
| License | CC BY 4.0 |
| Size | 5,856 pediatric (age 1–5) anterior-posterior chest X-rays, about 1.2 GB |
| Citation | D. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 172(5), 2018 |

## What to capture yourself

Nothing: this project must use public, de-identified datasets only. Do not photograph or upload real patient images, even with permission, unless it goes through an ethics approval process.

## Limitations and next steps

- **Domain shift.** The training images are pediatric. The demo images in `samples/` are mostly adult X-rays from other hospitals, so predictions on them show how the model behaves out of distribution, not its accuracy.
- **Shortcut learning.** Occlusion maps on this dataset sometimes light up text markers, borders or devices rather than lung fields. Point it out when you see it, because that is the purpose of the maps.
- **Patient leakage.** The Kaggle split is not patient-grouped in every case. Treat the test score as optimistic.

## Project layout

```
medical-screening-classifier/
├── medscreen/
│   ├── data.py        # folder parsing, subtype labels, stratified split, transforms
│   ├── model.py       # frozen pretrained backbone + new head
│   ├── metrics.py     # confusion matrix, P/R/specificity, AUCs, threshold choice, stratified report
│   ├── occlusion.py   # occlusion-sensitivity maps
│   ├── train.py       # python -m medscreen.train
│   ├── evaluate.py    # python -m medscreen.evaluate
│   └── predict.py     # python -m medscreen.predict
├── scripts/
│   ├── download_data.py
│   └── make_synthetic_data.py
├── samples/           # 9 openly licensed demo X-rays + SOURCES.md
└── tests/
```
