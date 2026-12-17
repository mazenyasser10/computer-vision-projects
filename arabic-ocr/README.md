# Arabic OCR: handwritten character classifier and word reader

CSE381 Project 14. Classical preprocessing (binarization, ruled-line removal, text-line
splitting, connected-component segmentation) feeds a CNN trained on the public **AHCD** and
**Hijja** handwritten-letter datasets. On top of that, a simple word reader puts the
characters back in right-to-left order and can snap the result to a lexicon. Its
word-level accuracy is reported, which was the brief's stretch goal.

![Pipeline on a real handwriting scan](docs/demo_ra-zay_annotated.png)

*Pipeline output on a scanned handwriting exercise (Wikimedia Commons, user Inselleben,
CC BY-SA 3.0, see [Sample images](#sample-images)). Each box is one segmented character with
its predicted letter. Green means confidence above 0.8, orange 0.5 to 0.8, red below 0.5.
The numbers give the reading order.*

## Pipeline

```
image ─► grey ─► Gaussian blur ─► Otsu / adaptive threshold (auto) ─► ink mask
      ─► remove ruled-paper lines (long horizontal/vertical morphological opening)
      ─► split into text lines (baseline peaks of the horizontal projection profile)
      ─► connected components (drop specks and margin-line leftovers)
      ─► group components that overlap horizontally (letter body + its dots / hamza)
      ─► sort right-to-left ─► crop, pad to square, 32×32 ─► CNN ─► letters
      ─► (optional) nearest lexicon word by edit distance
```

* `arabic_ocr/preprocess.py`: all classical steps. Every function has a docstring explaining
  its heuristic.
* `arabic_ocr/data.py`: loads AHCD and Hijja into one format. AHCD's CSVs are stored
  transposed, so the loader flips them back. Training images are re-cropped to their ink box
  exactly like segmented characters, so training and inference see the same geometry.
  Augmentation: small rotation, shift and scale, plus stroke dilation and erosion.
  Images are never flipped, because a mirrored letter is a different letter.
* `arabic_ocr/model.py`: `SmallCNN` (3 VGG-style blocks, about 0.8 M parameters) and a
  ResNet-18 adapted to 32×32 grey input, with optional ImageNet weights.
* `arabic_ocr/reader.py`: segmentation + classifier + lexicon.
* `arabic_ocr/labels.py`: 29 classes, the 28 letters plus hamza (ء), which only Hijja has.
  Both datasets use the same letter order.

## Results

All numbers come from CPU training on a 4-core machine. Every training run is
seeded (seed 0) and used 10% of the training split for validation. Test sets are the
official held-out splits.

### Character classification

| Model | Trained on | Test set | Accuracy | CPU time |
|---|---|---|---|---|
| SmallCNN, from scratch | AHCD | AHCD (3,360) | 97.95% | 4 min |
| ResNet-18 (32×32 stem), from scratch | AHCD | AHCD (3,360) | 98.18% | 27 min |
| **ResNet-18, ImageNet weights, fine-tuned** | AHCD | AHCD (3,360) | **98.33%** | 26 min |
| SmallCNN, pretrained on Hijja then fine-tuned | Hijja → AHCD | AHCD (3,360) | **98.07%** | 14 + 2 min |
| SmallCNN, from scratch | Hijja | Hijja (9,501) | **92.80%** | 14 min |
| SmallCNN, from scratch (demo model) | AHCD + Hijja | AHCD + Hijja (12,861) | **93.81%** | 23 min |
| the same combined model | | AHCD only / Hijja only | 97.44% / 92.53% | |

* For reference, the AHCD paper reports 94.9% and the Hijja paper reports 97% on AHCD and
  88% on Hijja. These numbers are comparable but come from different setups.
* Hijja is much harder than AHCD. Its letters were written by children aged 7 to 12, and it
  includes all positional forms (initial, medial, final), not just isolated letters.
* The Hijja → AHCD transfer gain (+0.12 points) is within run-to-run noise, so this single run does not
  show that transfer helps on AHCD.
* **ImageNet transfer learning** gives the best isolated-letter accuracy (98.33%), but on clean
  AHCD letters its gain over the same ResNet-18 trained from scratch (+0.15 points) is also within
  noise. Its real benefit shows on the harder word benchmark below, where letters come out of a
  binarize-and-segment pipeline instead of the dataset.
* The most common errors are between letters that differ only by dots or by size:
  zain ↔ thal, zain ↔ reh, zah → tah, dad → sad, qaf ↔ feh and dal ↔ lam
  (`python scripts/evaluate.py` prints these and draws a [confusion matrix](docs/confusion_ahcd.png)).

### Word-level accuracy (stretch goal)

No public dataset pairs AHCD-style letters with word labels, so
`scripts/word_benchmark.py` **synthesizes** test words. It takes 141 common Arabic words
([lexicon.txt](lexicon.txt)) and, for each letter, draws a random **held-out AHCD test
image** that no model saw during training. The letters are placed right-to-left with random
gaps, scale and baseline jitter, then rendered as dark ink on a noisy, unevenly lit "paper".
The full pipeline must then binarize, segment, order and classify the word.

1,000 words (seed 0, same words for every model):

| Model | Word accuracy | + lexicon correction | Character error rate |
|---|---|---|---|
| AHCD, no stroke-width augmentation | 43.7% | 85.1% | 23.4% |
| AHCD, with stroke-width augmentation | 71.1% | 92.6% | 11.6% |
| Hijja → AHCD | 67.6% | 90.4% | 13.1% |
| AHCD + Hijja | 69.2% | 91.5% | 12.2% |
| ResNet-18 from scratch, AHCD | 70.5% | 91.5% | 11.8% |
| **ResNet-18, ImageNet weights, AHCD** | **77.7%** | **93.3%** | **9.0%** |

The first four rows are SmallCNN. Segmentation produced the right number of characters for
95.2% of words.

* **ImageNet pretraining makes the classifier more robust to pipeline crops.** The same
  ResNet-18 reads 77.7% of words when started from ImageNet weights and 70.5% when trained from
  scratch, although both score about 98% on clean test letters. Generic edge and stroke filters
  learned on ImageNet transfer better to letters that were binarized, cropped and resized by the
  pipeline.

* The biggest single improvement came from augmenting stroke width during training (random
  3×3 dilation and erosion). Binarizing a photo changes pen thickness, and the classifier
  without this augmentation failed on it.
* Character error rate (CER) is about 6 times higher than the isolated-letter error, even
  though the letters come from the same test set. This shows the gap between a clean benchmark
  and a real pipeline. The most common word-level mistake is dal (د) read as heh or tah: a
  small letter, once cropped and resized, loses its size cue.
* **Caveat:** real Arabic handwriting joins most letters inside a word. These synthetic
  words use isolated forms, like text written letter by letter. Connected-component
  segmentation cannot split joined cursive into letters, so this reader does **not** handle
  normal cursive text. That would need a segmentation-free model such as a CRNN with CTC.

### Real handwriting (qualitative)

The three Commons scans in `samples/` are a learner's writing exercises on ruled paper.
Each has rows of single letters in several positional forms, followed by cursive words.
With the combined model:

* `alif.png`: 20 of the 21 marks are read as alef. One is read as heh.
* `ra-zay.png`, first row (reh and zain in isolated and joined forms): almost every mark
  lands in the reh/zain family, and the dot decides between them. The cursive sentence
  underneath is mostly wrong, as expected, because each joined word is segmented as one blob.
* `ba-ya.png`: most of the dotted letters in the first row are recognized, with many
  teh/theh/beh/yeh confusions. The cursive rows fail as expected.

## How to run

```bash
pip install -r requirements.txt
python scripts/download_data.py          # AHCD (GitHub mirror) + Hijja (official repo) into data/
python scripts/download_samples.py       # the 3 Commons handwriting scans into samples/

# train (CPU is fine)
python scripts/train.py --data ahcd --out runs/ahcd_scratch.pt
python scripts/train.py --data hijja --out runs/hijja.pt
python scripts/train.py --data ahcd --init runs/hijja.pt --lr 5e-4 --epochs 12 --freeze-epochs 2 --out runs/ahcd_from_hijja.pt
python scripts/train.py --data ahcd hijja --out runs/combined.pt

# evaluate
python scripts/evaluate.py --model runs/ahcd_scratch.pt --data ahcd
python scripts/word_benchmark.py --model runs/ahcd_scratch.pt --n 1000
python scripts/read_image.py samples/*.png --model runs/combined.pt --lexicon lexicon.txt

# unit tests (no datasets needed)
python -m pytest -q tests        # 8 tests, a few seconds
```

`read_image.py` writes an annotated image, the binarized mask and a sheet of the 32×32
crops the model actually sees to `outputs/read/`. Looking at the crop sheet is the fastest
way to debug segmentation.

Datasets, weights and outputs are git-ignored. Retraining everything takes about 45 minutes
on a laptop CPU.

### ImageNet transfer learning

`--arch resnet18 --imagenet` starts from torchvision's ImageNet ResNet-18. The first conv
layer is reduced to 3×3 with a single grey channel, by summing the RGB filters and keeping
the centre of each 7×7 kernel. Max-pool is removed for 32×32 input. All layers are fine-tuned
with the same schedule as SmallCNN (15 epochs, AdamW, one-cycle learning rate). On 4 CPU cores
an epoch takes about 105 s; on a GPU it takes a few seconds.

```bash
python scripts/train.py --data ahcd --arch resnet18 --imagenet --out runs/ahcd_resnet18_imagenet.pt
python scripts/train.py --data ahcd --arch resnet18 --out runs/ahcd_resnet18_scratch.pt   # baseline
python scripts/word_benchmark.py --model runs/ahcd_resnet18_imagenet.pt --n 1000
```

The ResNet-18 has about 11 M parameters (SmallCNN 0.8 M) and is about 7× slower per character on CPU (3.1 ms vs 0.4 ms),
so SmallCNN stays the default for the demo; the ImageNet model is the better choice when
accuracy matters more than speed.

## Data and licences

### Sample images

Downloaded by `scripts/download_samples.py`, not committed. The demo outputs in `docs/` are
derived from them and carry the same licence.

| File | Source | Author | Licence |
|---|---|---|---|
| `alif.png` | [File:Arabic_alphabet_alif.png](https://commons.wikimedia.org/wiki/File:Arabic_alphabet_alif.png) | Inselleben (Wikimedia Commons), 2005 | GFDL 1.2+ / [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `ba-ya.png` | [File:Arabic_alphabet_ba-ya.png](https://commons.wikimedia.org/wiki/File:Arabic_alphabet_ba-ya.png) | Inselleben (Wikimedia Commons), 2005 | GFDL 1.2+ / CC BY-SA 3.0 |
| `ra-zay.png` | [File:Arabic_alphabet_ra-zay.png](https://commons.wikimedia.org/wiki/File:Arabic_alphabet_ra-zay.png) | Inselleben (Wikimedia Commons), 2005 | GFDL 1.2+ / CC BY-SA 3.0 |

`docs/demo_*.png` are adaptations (boxes and labels drawn on the scans) and are licensed
CC BY-SA 3.0.

* **AHCD**: A. El-Sawy, M. Loey, H. El-Bakry, *Arabic Handwritten Characters Recognition
  Using Convolutional Neural Network*, WSEAS Trans. Computer Research, 2017.
  16,800 letters from 60 writers. The canonical copy is on Kaggle (`mloey1/ahcd1`, use
  `download_data.py --kaggle`). The default download uses a public GitHub mirror of the same
  CSVs ([yogeshjadhav7/arabic-handwriting-recognition](https://github.com/yogeshjadhav7/arabic-handwriting-recognition)).
* **Hijja**: N. Altwaijry, I. Al-Turaiki, *Arabic handwriting recognition system using
  convolutional neural network*, Neural Computing and Applications 33, 2021.
  47,434 letters from 591 children. [github.com/israksu/Hijja2](https://github.com/israksu/Hijja2).
  Label 29 is hamza. Class 1 (alef) also contains alef-with-hamza shapes.

## Limitations and next steps

* Cursive script is not supported (see above). The natural next step is a line-level CRNN + CTC
  trained on a word dataset such as KHATT or IFN/ENIT. Both require registration.
* The synthetic word benchmark is a proxy. No public set of photographed Arabic words written
  with separated letters and with text labels was available, so there is no real word-level
  accuracy; the real handwriting result above is qualitative.
* Classical segmentation assumes reasonably even lighting and dark ink on light paper. The
  `auto` threshold switches to adaptive thresholding when the background varies, but heavy
  shadows or text on textured backgrounds will break it.
* Dots are the main source of confusion. A small dot-count/position feature next to the CNN
  could help with ز/ذ/ر, ظ/ط and ض/ص.

## Project layout

```
arabic-ocr/
├── arabic_ocr/
│   ├── data.py          # AHCD / Hijja loaders
│   ├── labels.py        # class index <-> Arabic letter
│   ├── model.py         # SmallCNN and the ImageNet ResNet-18 option
│   ├── preprocess.py    # binarisation and letter segmentation
│   └── reader.py        # word reader (segment, classify, optional lexicon)
├── scripts/
│   ├── download_data.py     # AHCD and Hijja
│   ├── download_samples.py  # demo scans
│   ├── train.py / evaluate.py
│   ├── word_benchmark.py    # synthetic word benchmark
│   └── read_image.py        # read a photo of a word
├── tests/                   # segmentation, model and reader tests
├── lexicon.txt
└── docs/                    # annotated demo images
```
