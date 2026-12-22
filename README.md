# DermaC-GAN

Code, data partitions and analysis outputs for the article
**"Segmentation-Supervised GAN for Melanoma Synthesis"** (under review).

DermaC-GAN is a conditional generative adversarial network that synthesizes dermoscopic
images from a lesion mask and a diagnostic class. During training, a frozen auxiliary
segmenter *S* (ResUNet++) supervises the shape of the generated lesion through a
mask-consistency loss (ℒseg), and an independent segmenter *E* (DeepLabV3+), never used
in training, measures mask alignment. The synthetic melanomas are evaluated on three
quality levels (realism, alignment and diversity) and as training data for ResNet-50
melanoma classifiers tested on two external sets (PH2 and Derm7pt).

All code is an original PyTorch implementation. It runs on CUDA (Windows/Linux), Apple
MPS and CPU.

> The repository does not include dataset images, model weights or synthetic images.
> See [Data](#data).

---

## Repository structure

```
DermaC-GAN/
├── seg/                      Segmenters S and E: data, models, losses and metrics,
│                             preprocessing, mask quality control, frozen supervisor
├── dsa/                      DermaC-GAN: generator, discriminator, synchronized ADA,
│   └── models/               losses (N+1, LabelMix, R1), EMA, KID, classifier metrics
│
├── preprocess.py             1. Preprocessing of ISIC 2018, HAM10000, PH2 and Derm7pt (256 × 256)
├── make_splits.py            2. Train/validation partitions of ISIC 2018 Task 1 for S and E
├── make_ham_splits.py           Lesion-level partition of HAM10000
├── train.py                  3. Training of S (ResUNet++) and E (DeepLabV3+)
├── evaluate.py                  Per-image IoU and Dice with bootstrap confidence intervals
├── predict_masks.py          4. HAM10000 masks predicted by S
├── qc_diagnostico.py            Quality control of the predicted masks
├── curate_masks.py              Curated training lists for stages 1 and 2
├── dedup_phash.py               Duplicate search (pHash, intensity correlation, ORB alignment)
├── train_gan.py              5. Generator training (stages 1 and 2)
├── generate.py               6. Synthetic melanoma generation
├── eval_masks.py             7. KID, mIoU_E and supervisor bias (mIoU_S − mIoU_E)
├── diversity.py                 LPIPS and MS-SSIM diversity ratios
├── umbrales_faseC.py            Application of the quality thresholds
├── mosaicos_faseB.py            Mosaics of generated images
├── train_clf.py              8. ResNet-50 melanoma classifiers (D1–D8)
├── analyze_clf.py               AUC, DeLong, Holm, paired bootstrap, McNemar
├── espec_sens.py                Specificity at fixed sensitivity (M_A vs M_B)
├── smoke_test.py                End-to-end smoke tests without real data
│
├── entrenar_cola.ps1         Windows queue for generator training (reads experimentos.txt)
├── ejecutar_lista.ps1        Windows queue runner for evaluation, generation and classifiers
├── experimentos.txt          Exact arguments of the 15 generator runs (B1–B5 × 3 seeds)
├── colas/                    Exact arguments of every evaluation, generation and classifier run
│
├── splits/                   Data partitions (image IDs only)
├── data/HAM10000/curation/   Curated training IDs: stage 1 (6,587) and stage 2 (750)
├── data/*/processed/         Preprocessing configuration of each dataset
│
├── runs/                     Configuration, training log and summary of S and E
├── results/                  Segmenter evaluation, mask quality control, duplicate search
├── runs_gan/                 Configuration, training/KID logs and summary of each generator
├── results_gan/              Quality evaluation of the synthetic images (per image and summary)
├── runs_clf/                 Configuration, per-epoch log, predictions and synthetic images
│                             used by each classifier; statistical analysis in runs_clf/analisis
├── requirements.txt
└── LICENSE
```

File and folder names follow the Spanish naming used during the project
(for example, *colas* = queues, *umbrales* = thresholds, *etapa* = stage).

### Naming

| Code | Description |
|---|---|
| **B1**, **B2** | Stage-1 generators (seven classes). B1 with ℒseg; B2 without ℒseg. |
| **B3**, **B4**, **B5** | Stage-2 generators (melanoma). B3: ℒseg + ADA; B4: ADA only; B5: ℒseg only. |
| **D1**, **D2**, **D3** | Classifiers without synthetic images: no correction, oversampling, focal loss. |
| **D4**, **D5**, **D6** | + 1,000, 2,500 and 3,923 synthetic melanomas from B3. |
| **D7**, **D8** | + 2,500 synthetic melanomas from B4 and B5. |
| **M_B** | Baseline: best conventional classifier on validation (**D3**). |
| **M_A** | Proposal: best amount of synthetic images on validation (**D5**). |
| `_s0`, `_s1`, … | Seed (three per generator, five per classifier). |

---

## Method summary

- **Conditioning.** The semantic map has eight channels: background plus one lesion channel
  per HAM10000 class (akiec, bcc, bkl, df, mel, nv, vasc). The mask says *where* the lesion
  is and the class says *what* it is.
- **Generator and discriminator.** SPADE decoder with 3D noise (z_dim = 64); per-pixel
  U-Net discriminator with an N+1 loss; LabelMix (λ_LM = 10); lazy R1 (γ = 1, every 16
  iterations); EMA of G (0.999).
- **Mask-consistency loss.** ℒseg = BCE(S(x̃), m), with S frozen; the gradient flows through
  S into the generator.
- **Synchronized ADA.** Own implementation of the StyleGAN2-ADA "bgc" pipeline; geometric
  transforms are applied identically to the image and its semantic map, colour transforms
  to the image only. Target r_t = 0.6.
- **Two-stage training.** Stage 1: seven classes, 6,587 images, 150,000 iterations.
  Stage 2: melanoma, 750 images, 35,000 iterations, initialized from the stage-1 checkpoint
  of the same seed. In both stages the checkpoint with the lowest KID is kept.
- **Optimization.** Adam (β₁ = 0, β₂ = 0.999), lr_G = 1e-4, lr_D = 4e-4, 500-iteration
  linear warm-up, batch size 8.
- **Classifiers.** ResNet-50 pretrained on ImageNet, AdamW (lr 1e-4, weight decay 1e-4),
  cosine schedule, 30 epochs, batch size 32, 256 × 256 input. All configurations share the
  same augmentation (horizontal flip, random 90° rotation, brightness, contrast and
  saturation scaled by U[0.9, 1.1]).

The default value of every hyperparameter is in the `argparse` section of each script, and
the values actually used are stored in the `config.json` or `summary.json` of each run.

---

## Installation

Python 3.11 is recommended. Install PyTorch first, following
<https://pytorch.org/get-started/locally/> (CUDA build for NVIDIA GPUs; RTX 50-series GPUs
need CUDA ≥ 12.8). Then:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Apple Silicon, also set `export PYTORCH_ENABLE_MPS_FALLBACK=1`. bf16 (`--bf16`) is
used only on CUDA. MPS is not deterministic, so runs with the same seed can differ slightly.

KID downloads the torchvision Inception v3 weights, and LPIPS the AlexNet weights, the
first time they are used.

---

## Data

The datasets are not redistributed. Download them from their original sources:

| Dataset | Use | Source |
|---|---|---|
| HAM10000 and its lesion masks | Generator training, classifier training, validation and in-distribution test | Harvard Dataverse |
| ISIC 2018 Task 1 (training set) | Training and validation of S and E | ISIC Archive |
| PH2 | External test set | Dataset authors |
| Derm7pt | External test set | Dataset authors |

Preprocess them with `preprocess.py` (see `python preprocess.py --help`). The scripts expect
the following default locations, which can be changed with command-line arguments:

| Content | Default path |
|---|---|
| ISIC 2018 Task 1, preprocessed | `data/ISIC2018/processed/ISIC2018_train` |
| HAM10000 images, preprocessed | `data/HAM10000/processed/with_masks/images` |
| HAM10000 masks predicted by S | `data/HAM10000/masks_S/masks` |
| HAM10000 metadata | `data/HAM10000/HAM10000_metadata.csv` |
| PH2 and Derm7pt, preprocessed | `data/PH2Dataset/processed`, `data/derm7pt/processed` |
| Weights of S and E | `runs/S_resunetpp_seed1/best.pt`, `runs/E_deeplabv3plus_seed2/best.pt` |
| Synthetic images | `synth/<generator>_mel` |

The partitions (`splits/`) and the curated training lists (`data/HAM10000/curation/`) are
included, so the same images are used in every step.

---

## Reproduction

Each step reads the outputs of the previous one. The exact arguments of every run reported
in the article are in `experimentos.txt` and `colas/`; each line has the form
`NAME | script and arguments`.

### 1. Segmenters S and E

```bash
python make_splits.py --index data/ISIC2018/processed/ISIC2018_train/index.csv --seed 1 --out splits/isic2018_S_seed1.csv
python make_splits.py --index data/ISIC2018/processed/ISIC2018_train/index.csv --seed 2 --out splits/isic2018_E_seed2.csv
python train.py --arch resunetpp     --data-dir data/ISIC2018/processed/ISIC2018_train \
    --splits splits/isic2018_S_seed1.csv --out-dir runs/S_resunetpp_seed1 --seed 1
python train.py --arch deeplabv3plus --data-dir data/ISIC2018/processed/ISIC2018_train \
    --splits splits/isic2018_E_seed2.csv --out-dir runs/E_deeplabv3plus_seed2 --seed 2
```

Then predict the HAM10000 masks with S (`predict_masks.py`), run the quality control
(`qc_diagnostico.py`) and build the curated lists (`curate_masks.py`). The configuration
of the curation is in `data/HAM10000/curation/curation_config.json`.

### 2. Generators B1–B5

```bash
python train_gan.py --stage 1 --preset full --lambda-seg 1.0 --seed 0 --bf16 --out-dir runs_gan/B1_s0
python train_gan.py --stage 2 --preset full --lambda-seg 1.0 --seed 0 --bf16 \
    --init-from runs_gan/B1_s0/best_kid.pt --out-dir runs_gan/B3_s0
```

The 15 runs are listed in `experimentos.txt`. On Windows, `entrenar_cola.ps1` trains them
in order and resumes interrupted runs (`--resume auto`).

### 3. Quality evaluation and synthetic images

| Step | Queue | Output |
|---|---|---|
| Realism, alignment and diversity | `colas/faseC.txt` | `results_gan/faseC_*` |
| Quality thresholds | `colas/verificar_umbrales.txt` | `results_gan/umbrales_faseC` |
| Synthetic melanomas (1,308 per generator) | `colas/sinteticas.txt` | `synth/B*_s*_mel` |

### 4. Classifiers D1–D8

| Step | Queue | Output |
|---|---|---|
| D1–D3 (no synthetic images) | `colas/faseD_referencias.txt` | `runs_clf/D1–D3_s*` |
| D4–D6 (amount of synthetic images) | `colas/faseD_cantidad.txt` | `runs_clf/D4–D6_s*` |
| D7–D8 (synthetic images from B4 and B5) | `colas/faseD_componentes.txt` | `runs_clf/D7–D8_s*` |
| Statistical analysis | `python analyze_clf.py --runs runs_clf` | `runs_clf/analisis` |
| Specificity at fixed sensitivity | `python espec_sens.py --runs runs_clf` | `runs_clf/analisis_espec_sens` |

On Windows, run a queue from the repository root with
`.\ejecutar_lista.ps1 -Lista colas\<file>.txt`. On other systems, run each line's command
with `python`.

### Smoke test

```bash
python smoke_test.py --quick     # no real data, a few seconds
```

---

## Correspondence with the article

| Article | Files |
|---|---|
| Duplicate search | `results/dedup/`, `results/dedup_isic_vs_ham/` |
| Segmenter performance | `results/S_*`, `results/E_*`, `runs/*/summary.json` |
| Quality of the synthetic images (table) | `results_gan/faseC_etapa1`, `faseC_etapa2`, `faseC_div_etapa1`, `faseC_div_etapa2`, `umbrales_faseC` |
| Adaptive augmentation (p and r_t) | `runs_gan/B3_s*/train_log.csv`, `runs_gan/B4_s*/train_log.csv` (columns `ada_p`, `ada_rt`) |
| Checkpoint selection by KID | `runs_gan/*/kid_log.csv`, `runs_gan/*/summary.json` |
| Synthetic-image mosaic (figure) | `mosaicos_faseB.py` |
| Classifier configurations and AUC (tables) | `runs_clf/analisis/report.txt`, `ensemble.csv`, `comparisons.csv`, `pooled.csv` |
| Specificity at fixed sensitivity | `espec_sens.py` on `runs_clf/D3_s*`, `runs_clf/D5_s*` |

---

## Design references

The code was written from scratch. The following works were used only as design
references; no code was copied from their repositories.

| Component | Reference | What was used as reference |
|---|---|---|
| SPADE generator | Park et al. (2019), NVlabs/SPADE | SPADE normalization and residual blocks |
| Generator and discriminator | Sushko et al. (2022), boschresearch/OASIS | Decoder-only generator with 3D noise; per-pixel U-Net discriminator with N+1 loss; LabelMix; EMA with recomputed BN |
| Adaptive augmentation | Karras et al. (2020), NVlabs/stylegan2-ada | "bgc" pipeline and r_t heuristic for p |
| ResUNet++ | Jha et al. (2019) | Architecture of S |
| DeepLabV3+ | Chen et al. (2018), via segmentation-models-pytorch | Architecture of E |

---

## License

The code is released under the [MIT License](LICENSE). The datasets keep their own
licenses and terms of use.

## Author

Eduardo Sánchez Jiménez, Centro Nacional de Investigación y Desarrollo Tecnológico
(CENIDET), Tecnológico Nacional de México.
