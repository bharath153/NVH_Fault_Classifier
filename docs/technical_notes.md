# NVH Drivetrain Fault Classification — Technical notes

## Method

Generate synthetic vibration runs at varied operating speeds and noise levels. Extract whole-segment FFT magnitude bands and time-domain statistics for a random forest.

## Evaluation

Split by run so windows from the same run stay together. Five-fold grouped cross-validation uses training runs only. PCA is a descriptive visualization.

## Limitations

The fault signals are deliberately structured. Field performance requires measured runs and tests across machines and operating conditions.
