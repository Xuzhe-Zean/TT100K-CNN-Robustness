# Traffic Sign Recognition on TT100K: Robustness Analysis of CNN Classifiers Under Contrast Variations and Noise Interference

This repository contains the implementation code, evaluation scripts, selected result files, and figure-generation scripts for my DTS311TC Final Year Project.

## Project Overview

This project investigates the robustness of traffic sign classification models on a cropped TT100K classification subset. Three representative CNN backbones are evaluated:

- ResNet18
- AlexNet
- VGG16

The main focus is to analyse how these models perform under contrast variations and Gaussian noise interference. The project compares clean training, noise-augmented training, contrast-augmented training, and combined noise-plus-contrast training. A unified robustness evaluation pipeline is used to test all trained model variants under the same noise-contrast perturbation grid.

## Repository Structure

- `src/`: dataset preparation, model training, robustness evaluation, and real-scene prediction scripts
- `plotting/`: scripts used to generate figures for the dissertation
- `figures/`: selected figures used in the dissertation
- `results/`: selected numerical result files from the robustness evaluation
- `DAY_Light_test/`: selected real-scene case-study images, cropped traffic signs, and prediction outputs

## Main Scripts

The core implementation scripts include:

- `prepare_tt100k_cls.py`: constructs the cropped TT100K classification dataset from annotated road-scene images
- `train_baseline.py`: trains the clean baseline CNN models
- `train_baseline_B_low_noise.py`: trains the low-noise augmentation models
- `train_baseline_B_medium_noise.py`: trains the medium-noise augmentation models
- `train_baseline_B_high_noise.py`: trains the high-noise augmentation models
- `train_baseline_B_low_low_contrast.py`: trains the low-contrast augmentation models
- `train_baseline_B_medium_low_contrast.py`: trains the medium-low-contrast augmentation models
- `train_baseline_B_high_low_contrast.py`: trains the strong low-contrast augmentation models
- `train_baseline_B_low_noise_contrast.py`: trains the low combined noise-and-contrast augmentation models
- `train_baseline_B_medium_noise_medium_low_contrast.py`: trains the moderate combined augmentation models
- `train_baseline_B_high_noise_high_low_contrast.py`: trains the strong combined augmentation models
- `evaluate_TT100K_all_versions.py`: evaluates all trained model versions on the shared noise-contrast robustness grid
- `manual_crop_test_signs.py`: supports manual extraction of real-scene traffic sign crops
- `predict_real_scene_crops_all_models.py`: applies trained model variants to real-scene cropped traffic signs

## Data Availability

The original TT100K images and the processed cropped classification dataset are not included in this repository due to dataset size and redistribution considerations.

To reproduce the dataset construction process, users should first obtain the TT100K dataset from the official source and place the images and annotation files under the expected local folder structure. The cropped classification dataset can then be generated using the dataset preparation script.

The selected result files and figures included in this repository are provided to support transparency and reproducibility of the dissertation results.

## How to Run

### 1. Prepare the cropped TT100K classification dataset

```bash
python src/prepare_tt100k_cls.py
```

### 2. Train the clean baseline models

```bash
python src/train_baseline.py
```

### 3. Train noise-augmented models

```bash
python src/train_baseline_B_low_noise.py
python src/train_baseline_B_medium_noise.py
python src/train_baseline_B_high_noise.py
```

### 4. Train contrast-augmented models

```bash
python src/train_baseline_B_low_low_contrast.py
python src/train_baseline_B_medium_low_contrast.py
python src/train_baseline_B_high_low_contrast.py
```

### 5. Train combined noise-and-contrast models

```bash
python src/train_baseline_B_low_noise_contrast.py
python src/train_baseline_B_medium_noise_medium_low_contrast.py
python src/train_baseline_B_high_noise_high_low_contrast.py
```

### 6. Run the full robustness evaluation

```bash
python src/evaluate_TT100K_all_versions.py
```

### 7. Run the real-scene case-study prediction

```bash
python src/manual_crop_test_signs.py
python src/predict_real_scene_crops_all_models.py
```

## Result Files

The `results/` folder contains selected numerical outputs used in the dissertation, including robustness evaluation summaries and clean-test comparison results.

The full robustness benchmark evaluates model performance over a two-dimensional perturbation grid containing multiple Gaussian noise levels and multiple contrast factors. The reported metrics include:

- Accuracy
- Macro Recall
- Macro F1

## Figures

The `figures/` folder contains selected figures used in the dissertation, including:

- experimental workflow diagrams
- perturbation-grid illustrations
- clean-test comparison plots
- robustness curves
- surface and contour visualisations
- real-scene case-study figures

## Notes

Large model weights, the original TT100K images, and full intermediate training-output folders are not included in this repository. This repository is intended to provide the implementation logic, selected results, and reproducibility materials for reviewing and understanding the project.

## Author

Junxiang Sheng  
DTS311TC Final Year Project  
School of AI and Advanced Computing  
Xi'an Jiaotong-Liverpool University
