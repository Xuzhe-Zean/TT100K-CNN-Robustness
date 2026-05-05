# Traffic Sign Recognition on TT100K: Robustness Analysis of CNN Classifiers Under Contrast Variations and Noise Interference

This repository contains the implementation code, evaluation scripts, selected result files, and figure-generation scripts for my DTS311TC Final Year Project.

## Project Overview

This project evaluates the robustness of CNN classifiers for traffic sign recognition on a cropped TT100K classification subset. Three CNN backbones are compared: ResNet18, AlexNet, and VGG16. The models are evaluated under contrast variations and Gaussian noise interference.

## Repository Structure

- `src/`: dataset preparation, training, robustness evaluation, and real-scene prediction scripts
- `plotting/`: scripts used to generate figures for the report
- `figures/`: selected figures used in the dissertation
- `results/`: selected numerical result files
- `examples/`: selected example images or real-scene crops

## Data Availability

The original TT100K images are not included in this repository due to dataset size and redistribution considerations. Users should download TT100K from the official source and place the images under the expected local folder structure before running the dataset preparation script.

## How to Run

Prepare the cropped classification dataset:

```bash
python src/prepare_tt100k_cls.py