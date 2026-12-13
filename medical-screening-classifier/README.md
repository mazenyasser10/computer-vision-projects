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

Trained on CPU (4 cores) using the full dataset: 4,448 train / 784 val / 624 test images, pre-shrunk to a 256 px short side. Inputs were 224 px with ImageNet ResNet-18 weights (timm's A1 recipe, loaded from GitHub releases), class-weighted loss and a Youden threshold picked on validation. The head-only run had 6 epochs at about 80 s each. The fine-tuned run added 4 epochs with `layer4` unfrozen. All numbers below are on the official **test** split. The full reports are in [`results/`](results/).

| Metric (test, threshold chosen on val) | ResNet-18, frozen backbone + head | + fine-tune `layer4` |
|---|---|---|
| Threshold | 0.47 | 0.48 |
| Confusion matrix [[TN, FP], [FN, TP]] | [[131, 103], [27, 363]] | [[133, 101], [10, 380]] |
| Sensitivity (recall) | 0.931 | **0.974** |
| Specificity | 0.560 | 0.568 |
| Precision (PPV) | 0.779 | 0.790 |
| NPV | 0.829 | 0.930 |
| F1 | 0.848 | 0.873 |
| Accuracy / balanced accuracy | 0.792 / 0.745 | 0.822 / 0.771 |
| ROC-AUC / PR-AUC | 0.895 / 0.931 | **0.921 / 0.943** |
| Recall on bacterial (n=242) / viral (n=148) | 0.917 / 0.953 | 0.971 / 0.980 |
| *Validation*: sensitivity / specificity / ROC-AUC | 0.938 / 0.941 / 0.984 | 0.978 / 0.941 / 0.994 |

![Test confusion matrix, fine-tuned model](results/confusion_matrix_finetune.png) ![ROC and precision-recall curves, fine-tuned model](results/roc_pr_curves_finetune.png)

**What the numbers say**

- **High sensitivity, poor specificity.** The model misses only 10 of 390 pneumonia cases, but it flags 101 of 234 normal X-rays as pneumonia. For a screening tool that trade-off points the right way, since a missed case is worse than a referral. Still, a 43% false-alarm rate on healthy children is too high to be useful.
- **Validation is much better than test**, with specificity of 0.94 on val vs 0.57 on test. There are two reasons:
  1. The validation set is an image-level random split of `train/`, so X-rays of the same child can appear in both train and val.
  2. The Kermany test set is known to differ from train. Many published models show this same specificity drop.
  
  The test numbers are the honest ones. A patient-grouped validation split would give a more realistic threshold. That is the first thing to fix next.
- **Fine-tuning `layer4` helped across the board.** ROC-AUC went from 0.895 to 0.921, and missed pneumonias fell from 27 to 10. Fine-tuning costs about 20% more time per epoch.
- **Stratified by subtype** (stretch goal): viral pneumonia is caught slightly more often than bacterial (0.98 vs 0.97). That goes against the intuition that diffuse viral patterns are harder. The gap is small, so treat it as "no meaningful difference" at this sample size.

### Occlusion maps

Each map uses a 32 px grey patch with stride 8. **Red** marks regions whose occlusion lowers P(pneumonia), meaning the model uses them as evidence for pneumonia. **Blue** marks regions whose occlusion raises it.

![Occlusion maps on four test X-rays](results/occlusion_test_examples.png)

*Test images from top to bottom:*
- *A normal correctly passed (P=0.37). The whole lung field pulls toward "normal".*
- *The worst false positive (a normal scored P=1.00). Evidence concentrates on the upper-right lung and mediastinum.*
- *A bacterial case (P=0.99), with evidence along the right heart border and the lung next to it.*
- *A viral case (P=0.99). The strongest evidence sits in the **top-left image corner, outside the lungs**. That is a sign of shortcut learning from positioning, collimation or markers, not pathology.*

*When the model is very confident, a single 32 px patch barely moves the probability, so those maps have small magnitudes (about 0.01).*

On the openly licensed adult X-rays in `samples/`, the model flags 3 of the 4 normals as pneumonia (P = 0.90–0.97), while all 5 pneumonias are flagged. That is the expected pediatric-to-adult **domain shift**: the model has never seen adult anatomy. See [`results/occlusion_samples.png`](results/occlusion_samples.png).

## How to run

```bash
cd medical-screening-classifier
pip install -r requirements.txt

# 1. get the data: GitHub mirror of the Kaggle dataset, no account needed (~1.2 GB, slow blob-by-blob clone)
python scripts/download_data.py --source github --out data
#    or via Kaggle: pip install kaggle, token in ~/.kaggle/kaggle.json, then: python scripts/download_data.py --out data

# 1b. optional but recommended on CPU: shrink once so JPEG decoding isn't the bottleneck
python scripts/resize_dataset.py data/chest_xray data/chest_xray_256 --size 256

# 2. train (this is the exact command behind the "fine-tune layer4" column; drop --finetune-epochs for the head-only one)
#    --weights timm-github fetches ImageNet weights from GitHub; the default (torchvision) uses download.pytorch.org
python -m medscreen.train --data data/chest_xray_256 --out runs/resnet18 --weights timm-github --epochs 6 --finetune-epochs 4

# 3. evaluate on the test split -> runs/resnet18/test_report.json, confusion_matrix.png, roc_pr_curves.png
python -m medscreen.evaluate --data data/chest_xray_256 --ckpt runs/resnet18/model.pt

# 4. classify the demo images and save occlusion maps -> runs/resnet18/demo/*_occlusion.png
python -m medscreen.predict --ckpt runs/resnet18/model.pt samples/*.jpg --out runs/resnet18/demo
```

On a 4-core CPU with the 256 px copy, one epoch takes about 80 s head-only and about 95 s while fine-tuning, so the full run is about 15 minutes. A GPU makes it far faster. Lower `--img-size` or `--stride` (in `predict`) if needed. `data/` and `runs/` are git-ignored, and weights are never committed.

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
| Dataset | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), originally [Mendeley Data rscbjbr9sj v2](https://data.mendeley.com/datasets/rscbjbr9sj/2). The results above used the GitHub mirror [probml/chest_xray_kaggle](https://github.com/probml/chest_xray_kaggle) at commit `551b993`, which has the same files and splits (5,216 / 16 / 624). |
| Pretrained weights | timm `resnet18.a1_in1k` (Apache-2.0), [GitHub release](https://github.com/huggingface/pytorch-image-models/releases/tag/v0.1-rsb-weights). Its state dict loads straight into torchvision's ResNet-18. |
| License | CC BY 4.0 |
| Size | 5,856 pediatric (age 1–5) anterior-posterior chest X-rays, about 1.2 GB |
| Citation | D. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 172(5), 2018 |

## What to capture yourself

Nothing: this project must use public, de-identified datasets only. Do not photograph or upload real patient images, even with permission, unless it goes through an ethics approval process.

## Limitations and next steps

- **Domain shift.** The training images are pediatric. The demo images in `samples/` are mostly adult X-rays from other hospitals, so predictions on them show how the model behaves out of distribution, not its accuracy.
- **Shortcut learning.** Occlusion maps on this dataset sometimes light up text markers, borders or devices rather than lung fields. Point it out when you see it, because that is the purpose of the maps.
- **Patient leakage in validation.** Our validation split is image-level, so children with several X-rays can land in both train and val. That inflates the validation numbers (see Results). Next step: group the split by patient ID (`personNNN_` / `IM-NNNN` in the file names).
- **Specificity on test is low (0.57).** Ideas to try:
  - pick the threshold on a patient-grouped val set
  - stronger augmentation (contrast, crops)
  - fine-tune more blocks
  - crop to the lung fields so the model can't use corners and markers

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
│   ├── download_data.py     # --source github | kaggle
│   ├── resize_dataset.py    # one-off 256 px copy for fast CPU training
│   └── make_synthetic_data.py
├── samples/           # 9 openly licensed demo X-rays + SOURCES.md
├── results/           # test reports, training logs, confusion matrices, curves, occlusion figures
└── tests/
```
