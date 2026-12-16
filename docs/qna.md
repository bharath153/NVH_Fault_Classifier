# NVH Drivetrain Fault Classification — Interview questions

## What does the implementation do?

Generate synthetic vibration runs at varied operating speeds and noise levels. Extract whole-segment FFT magnitude bands and time-domain statistics for a random forest.

## How are results evaluated?

Split by run so windows from the same run stay together. Five-fold grouped cross-validation uses training runs only. PCA is a descriptive visualization.

## What limits the conclusions?

The fault signals are deliberately structured. Field performance requires measured runs and tests across machines and operating conditions.
