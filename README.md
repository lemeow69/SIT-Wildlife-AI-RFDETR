# SIT Wildlife AI • RF-DETR

**Phase 2 research handover for Mr Chandra and future students**  
Tze Xuan · Private project · Four Singapore wildlife species

[Two-page handover](documentation/report.pdf) · [Results workbook](https://sitsingaporetechedu-my.sharepoint.com/:x:/g/personal/2500326_sit_singaporetech_edu_sg/IQDy6FE_DV1sS7rxcdgRVR67AR_trz4032AMEADeYki0d1c?web=1) · [Source credits](image_sources/all.tsv) · [Usage conditions](RIGHTS.md)

**Start with Small 400 for a field trial.** On 113 matched photos it detected 105 of 108 labelled animals with four false alarms at 0.50 confidence. Raising confidence to 0.80 cut that to one false alarm and five misses. Small 399 achieved the highest mAP across strict box overlaps. Whether fewer alerts justify missing additional sightings depends on the review workflow.

## Start here

1. To inspect the evidence without a GPU, open the report and the [per-species scores](results/species.md). For the separate test of partly hidden animals see [occlusion results](results/occlusion80.md).
2. For photos, open the [399 gallery archive](https://drive.google.com/file/d/1BonlxVLpN5eAyp9oX3EgIKenVujho6lw/view), [400 gallery archive](https://drive.google.com/file/d/1JhFyPQ-AgctTjMriHiyX6RY2UbbT8c_7/view) or [80-photo PDF](https://drive.google.com/file/d/1uljNGI8JpAmqkYnjsk4xaGDZwJHzLAYg/view) with project access. Extract each gallery as a folder before opening its index. For a full clone, open the gallery index locally. GitHub file previews display HTML source. Keep everything private.
3. For the original artefacts use the [399 Drive folder](https://drive.google.com/drive/folders/1ptvslDVaOQc_rbk7Qw4_TVCpXunJTYYb), [400 Drive folder](https://drive.google.com/drive/folders/1QuISS27Ysgw-KigOPEalBx117wo89eQ9) and [file inventory](models/drive-inventory.tsv). Drive and SharePoint permissions are separate from repository access.

## What we tested

The project investigates whether object detection can reduce manual camera-trap review without losing important sightings. RF-DETR encodes visual features with a transformer backbone and uses object queries to predict species and boxes. Small and Medium were each fine-tuned jointly on all four species. COCO category IDs 1–4 are clouded monitor, common emerald dove, white-crested laughingthrush and spotted dove. The prediction interface uses zero-based class indices. Backgrounds and unrelated animals carry zero target boxes.

Phase 1 established a clean labelled target baseline. Phase 2 added empty forests, non-target animals, low-light examples and augmentation before and during training. This repository focuses on the final two designs. Earlier 200 and 300 experiments are summarised in the workbook.

| Dataset | Target originals | Forest | Other animals | Original train | Saved train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| 399 | 152 (38 per class) | 22 | 6 | 180 | 399 | 113 | 113 |
| 400 | 1,600 (400 per class) | 180 | 16 | 1,796 | 1,796 | 224 | 224 |

**399 counts the final training set. 400 counts original target photos per species.** The 399 experiment added 219 variants for a final mix of 336 targets, 49 forest and 14 unrelated animals. It retained the fixed validation and test splits from Phase 2 200. The 400 experiment transformed each training original once. Source photographs were grouped before augmentation. Neither holdout received random transforms. Use the saved split manifests instead of making another random split.

### Before and during training

| Setting | 399 | 400 |
|---|---|---|
| Daytime rotation, either direction | 1.5–5° | 3–12° |
| Dim or nighttime rotation | 1–3° | 2–5° |
| Daytime target saturation | ±4% | ±8% |
| Online horizontal flip | 35% | 50% |
| Online brightness and contrast | 20% chance, ±5% | 30% chance, ±10% |

The offline transforms fit the rotated image inside a padded square and recalculate axis-aligned boxes from all four corners. Online changes are sampled again on each pass and add no saved files. [Gentle settings](configs/399.json) and [400 settings](configs/400.json) record the two recipes.

### Training configuration

| Parameter | Value |
|---|---|
| Initial model | Pretrained RF-DETR 1.11.2 Small or Medium, trainable encoder |
| Resolution and hardware | 640 × 640, single Colab Tesla T4, FP16 mixed precision |
| Schedule | 25 epochs, seed 42, validation every epoch, early stopping off |
| Optimiser | AdamW, weight decay 0.0001, gradient norm limit 0.1 |
| Base learning rates | Detector 0.00005, encoder 0.000075 |
| Learning-rate schedule | 1 warm-up epoch, cosine decay to 10% of base rate |
| Layer and component decay | 0.8 and 0.7 |
| Batch | 2 images, 8 accumulation steps, effective 16. Evaluation batch 2 |
| Memory and loading | Gradient checkpointing enabled, 2 workers, CPU augmentation |
| Multi-scale, expanded scales, scale jitter | All disabled |
| Exponential moving average | Decay 0.993, warm-up constant 100 |
| Checkpointing | Every epoch. Final evaluation uses epoch 25 EMA |

[399 training arguments](configs/run399.json) · [400 training arguments](configs/run400.json) · [Training logs](results/logs)

## Results on the same 113 test photos

These are the 100 target photos (25 per species, 108 animals), 11 forest photos and two other animal photos shared by both exports. Image hashes and labels match. The 400 native test includes another 111 photos. Its 224-photo scores answer a different question.

At confidence ≥0.50, predictions are ranked and matched once to a same-species label with intersection over union (IoU) ≥0.50. Precision is the fraction of detections that match, recall the fraction of labels found and F1 their harmonic mean per species. Percentages below are macro averages over species. True positives (TP), false alarms (FP) and misses (FN) are summed counts. AP uses ranked predictions starting at 0.001 with up to 500 detections. mAP averages across species at each overlap requirement. The 50–95 column averages ten overlap levels in steps of five points.

| Model | mAP 50 | mAP 75 | mAP 50–95 | Precision | Recall | F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small 399 | 96.59 | 88.48 | 75.67 | 86.25 | 92.80 | 89.30 | 100 | 16 | 8 |
| Medium 399 | 96.65 | 87.77 | 74.72 | 89.09 | 91.72 | 90.36 | 99 | 12 | 9 |
| Small 400 | 99.61 | 78.89 | 66.19 | 96.50 | 97.31 | 96.88 | 105 | 4 | 3 |
| Medium 400 | 99.76 | 77.52 | 67.85 | 96.32 | 97.31 | 96.79 | 105 | 4 | 3 |

[Detailed scores, hashes and source reports](results/common113.json)

| Model | FP / FN at 0.50 | FP / FN at 0.80 | Forest FP at 0.50 | Other-animal FP at 0.50 |
|---|---:|---:|---:|---:|
| Small 399 | 16 / 8 | 3 / 27 | 2 | 2 |
| Medium 399 | 12 / 9 | 2 / 20 | 0 | 2 |
| Small 400 | 4 / 3 | 1 / 5 | 0 | 0 |
| Medium 400 | 4 / 3 | 2 / 7 | 0 | 1 |

All four made zero false detections on the 13 negative photos at 0.80. Other false alarms occurred on photos containing targets. Two non-target photos are too few to estimate field performance reliably. A confidence cutoff of 0.80 does not guarantee 80% accuracy.

### Independent occlusion test

Precision / recall (%) on 20 partly hidden animals per species at confidence 0.50 and IoU 0.50. Never mix these 80 photos into the 113-photo comparison or use them for tuning.

| Species | Small 399 | Medium 399 | Small 400 | Medium 400 |
|---|---:|---:|---:|---:|
| Macro mean | 83.16 / 82.50 | 79.62 / 78.75 | 89.73 / 86.25 | 88.29 / 85.00 |
| Clouded monitor | 82.35 / 70.00 | 76.47 / 65.00 | 89.47 / 85.00 | 94.74 / 90.00 |
| Common emerald dove | 94.74 / 90.00 | 89.47 / 85.00 | 94.44 / 85.00 | 84.21 / 80.00 |
| White-crested laughingthrush | 66.67 / 90.00 | 64.29 / 90.00 | 90.00 / 90.00 | 90.00 / 90.00 |
| Spotted dove | 88.89 / 80.00 | 88.24 / 75.00 | 85.00 / 85.00 | 84.21 / 80.00 |

The 400 values come from the Phase 2 400 worksheet, rows 61–65. The older 16-photo test is a separate experiment. Its predictions cannot be used to reconstruct these 80-photo scores.

## Model files

The four manifests contain the exact SHA-256, size and private Drive link for each of 28 binaries per model. Download only what you need. Use **last_ema.pth** to reproduce the report. The two best-weight exports are alternatives selected during validation. The 25 full checkpoints are numbered 0–24 and include optimiser state. Checkpoint 24 already completed training.

| Model | Evaluated weights | Training history |
|---|---|---|
| small_399 | [Epoch 25 EMA](https://drive.google.com/file/d/15GQvPu699dSjHMcyn0fLC58JuTz8pTK3/view?usp=drivesdk) | [Best and resumable files](models/small_399/manifest.json) |
| medium_399 | [Epoch 25 EMA](https://drive.google.com/file/d/1DjYqUacQvmnc_qTpCm3wtHJCu3pcFjnF/view?usp=drivesdk) | [Best and resumable files](models/medium_399/manifest.json) |
| small_400 | [Epoch 25 EMA](https://drive.google.com/file/d/1dDQmH6hrTK8rPfupKFC1UIncrSTL92OW/view?usp=drivesdk) | [Best and resumable files](models/small_400/manifest.json) |
| medium_400 | [Epoch 25 EMA](https://drive.google.com/file/d/1uKQU20TKQt6ZqRLUJtkgjuqdz1Pdb39Z/view?usp=drivesdk) | [Best and resumable files](models/medium_400/manifest.json) |

## Reproduce or extend the work

Use a private checkout and a compatible Python 3.12 environment. The two [Colab notebooks](notebooks) are portable adaptations with training disabled by default. They call the same scripts as the commands below. The recorded [versions](requirements.txt) are from the experiment environments. Choose the matching CUDA build of PyTorch first. The original runs used torch 2.14.1+cu130 and torchvision 0.29.1+cu130.

~~~bash
gh repo clone lemeow69/SIT-Wildlife-AI-RFDETR
cd SIT-Wildlife-AI-RFDETR
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run.py config small400
~~~

**Restore from Drive if needed.** Download the numbered COCO archive parts from the inventory into a local folder. Keep all filenames intact. The following commands verify and restore the split images from two 399 parts, six 400 parts and the separate occlusion ZIP. For the last command, place the corresponding last_ema.pth in the same download folder or point it at your mounted Drive. It checks the hash before copying. Use only trusted model files.

~~~bash
python scripts/restore.py /path/to/downloads 399
python scripts/restore.py /path/to/downloads 400
python scripts/restore.py /path/to/downloads 80
python scripts/restore.py /path/to/downloads small400
python scripts/run.py evaluate small400 --test common --output runs/common50
python scripts/run.py evaluate small400 --test common --threshold 0.80 --output runs/common80
python scripts/run.py evaluate small400 --test occlusion --output runs/hidden
python scripts/run.py predict small400 --image /path/to/photo.jpg --threshold 0.80
~~~

Replace small400 with medium400, small399 or medium399 as needed. Evaluation supports common (113), native (113 or 224) and occlusion (80). It saves boxes and metrics to a new folder. Pass --weights to use another trusted file. The default device is CUDA.

**Optional future training.** Run only for a new experiment. Start with the appropriate pretrained architecture. For an interruption, choose the latest complete trusted checkpoint from the same run and a new output folder. The epoch limit includes epochs already completed. Do not resume from a .pth inference export.

~~~bash
python scripts/run.py train small399 --output runs/fresh399
python scripts/run.py train small399 --resume runs/fresh399/checkpoint_9.ckpt --output runs/resumed399
~~~

## Explore a full checkout

Use the **main** branch for the full dataset and galleries. The smaller **handover** branch is a recovery copy with links and annotations. If you cloned that branch first, fetch main and switch to it in a clean checkout. Keep restored files in a separate folder to avoid conflicts.

Open [galleries/index.html](galleries/index.html) locally in a browser. Select a split, species or lighting condition where available. Toggle boxes to inspect labels. The [prediction viewer](galleries/compare.html) compares the four models against the same 113 ground truths. The 400 experiment's original training images are in `datasets/phase2_400/originals`. The 399 training directory contains both originals and saved variants. Use the membership files to distinguish them. Records without boxes are intentional.

The following checks need no GPU. Run them from the repository root in a virtual environment. The augmentation commands replay the saved offline transformations and check pixels and boxes. Random training-time transforms are transient. The split command reconstructs the recorded assignment in a new directory.

~~~bash
python -m pip install -r requirements-eval.txt
python scripts/verify.py
python scripts/compare.py --output runs/recomputed.json
python scripts/verify_results.py
python scripts/augmentation.py 399
python scripts/augmentation.py 400
python scripts/split.py 399 runs/split399
~~~

## Private downloads

The [Phase 2 release](https://github.com/lemeow69/SIT-Wildlife-AI-RFDETR/releases/tag/phase2-v1) is the mirror for the four final EMA exports and optional source archives. If unavailable, use the Drive manifests below. Full checkpoints and alternative best weights stay on Drive. Sign into the GitHub CLI with project access. The download command checks the file against its training record.

~~~bash
python scripts/run.py download small400
gh release download phase2-v1 -p 'originals-*.zip' -D downloads
(cd downloads && shasum -a 256 -c ../image_sources/archive.sha256)
~~~

The thirteen ZIPs contain 2,318 unique raw photographs named by SHA-256. Six raw files were withheld for metadata review. Their prepared images, labels and attribution are retained. The archives are optional for inference, evaluation and training from the prepared images. See the [source register](image_sources/all.tsv) before reusing any photographs.

## What to try next

1. Keep the full 400 dataset fixed and change only the maximum daytime rotation from 12° to 5°. Rotating elongated animals can enlarge axis-aligned labels. The current experiments changed both augmentation and source diversity, so they cannot isolate that explanation for the mAP difference.
2. Select a threshold on validation data with the reviewer’s tolerance for false alerts and missed sightings in mind. Check it on new camera-trap data from different sites. The existing tests have already informed model recommendations.
3. Add real night images, especially white-crested laughingthrushes, and more unrelated animals. Keep infrared and colour examples separately identifiable. Test additional species before extrapolating the 399-image result.

## Handover rules

Keep this repository private. Grant GitHub access and cloud file access separately to approved project members. Keep original attribution and licence notices with every derivative. Do not publish photos, model files, credentials or location data to a public website. See [usage conditions](RIGHTS.md).
