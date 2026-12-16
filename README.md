# NVH Drivetrain Fault Classification

Generate synthetic vibration runs at varied operating speeds and noise levels. Extract whole-segment FFT magnitude bands and time-domain statistics for a random forest.

## Evaluation

Split by run so windows from the same run stay together. Five-fold grouped cross-validation uses training runs only. PCA is a descriptive visualization.

## Scope

The fault signals are deliberately structured. Field performance requires measured runs and tests across machines and operating conditions.

## Saved results

The script writes [metrics.json](metrics.json) and figures in [plots](plots/).

| Metric | Value |
|---|---|
| train_group_cv_accuracy | 0.9864 |
| train_group_cv_f1_macro | 0.9863 |
| test_accuracy | 0.9958 |

[Figure 1](plots/fig1_spectra.png) · [Figure 2](plots/fig2_confusion_matrix.png) · [Figure 3](plots/fig3_pca_feature_space.png) · [Figure 4](plots/fig4_feature_importance.png)

## Run

~~~bash
python -m pip install -r requirements.txt
python src/train_classifier.py
~~~

Run from the repository root. Results use fixed random seeds. Numerical results can vary across library versions.

## Notes

[Technical notes](docs/technical_notes.md) · [Interview questions](docs/qna.md)
