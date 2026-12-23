# Research Paper

## Overview
This repository showcases **An Empirical Benchmark of Supervised Classifiers Across High-Dimensional Tabular and Imbalanced Sensor Domains**. Extending Caruana & Niculescu-Mizil (2006), the paper runs 108 leak-free, cross-validated experiments (540 inner CV grid fits) across 20/80, 50/50, and 80/20 splits on three UCI datasets: **PIRvision FoG Detection** (sensor occupancy), **Secondary Mushroom** (128 high-dimensional categorical/continuous features), and **Accelerometer Gyro Mobile Phone** (severely imbalanced motion data).

## What It Accomplishes
- **Validates classic model rankings:** Across all nine dataset-split pairs, decision-tree ensembles lead—**Random Forest** ranks #1 (mean rank 1.22) and **Histogram-Based Gradient Boosting** ranks #2 (1.89), ahead of a **3-layer MLP** (3.00) and **Logistic Regression** (3.89).
- **Maps data-size scaling:** Shows when larger training splits cut error sharply (e.g., PIRvision Random Forest error dropping from 0.68% to 0.09%) versus where linear bias or skew creates plateaus.
- **Surfaces imbalance & metric blind spots:** Demonstrates that unweighted training and raw accuracy can mask minority-class collapse on skewed sensor streams, making **ROC-AUC** essential alongside accuracy and F1.
- **Enforces leakage-free engineering:** Keeps scaling, encoding, and tuning inside `scikit-learn` pipelines (`ColumnTransformer` + `GridSearchCV`) with temporal leakage fields removed.

## **Full Paper can be found in cogs-final-paper.pdf**
