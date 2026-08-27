# Device-Evidence Regression Demo

This repository provides a compact, executable example of a device-level evidence model for published lithium-battery experiments. Each row represents a battery performance observation encoded from its associated materials, processing, device configuration, and testing context. The example uses the final numerical model inputs to demonstrate random five-fold LightGBM regression.

The released matrix is anonymized and model-ready; the underlying S-SPP schema and feature-construction pipeline are not included.

## Dataset

The demo contains:

- 9,965 experimental performance observations;
- 6,622 anonymized sparse numerical features;
- observations originating from 944 lithium-battery papers;
- experimental specific capacity as the regression target;

Within the lithium-battery scope, the dataset is not limited to a single electrode chemistry or cell format. The source literature contains heterogeneous material systems, electrode architectures, processing routes, device configurations, and testing protocols.

## Files

- `data/X.npz`: anonymized CSR sparse feature matrix.
- `data/samples.csv`: sample identifiers, regression targets, and provenance metadata.
- `fit_lightgbm.py`: reproducible LightGBM regression workflow.
- `requirements.txt`: Python dependencies.

Supporting model assets are loaded automatically from the `data/` directory. The matrix columns are intentionally anonymized and are not accompanied by semantic feature names or reconstruction metadata.

For observations originating from verified open-access publications, `samples.csv` provides the original DOI. DOI values are provenance metadata and are not supplied to the model; entries for other publications are left blank.

## Run

```bash
python -m pip install -r requirements.txt
python fit_lightgbm.py
```

The script writes out-of-fold predictions and aggregate metrics to `outputs/`. The default workflow reproduces a pooled out-of-fold R^2 of approximately 0.7611.

## Evaluation

The example reports pooled out-of-fold metrics from random five-fold cross-validation. It is a modeling demonstration rather than a raw literature database or a source-isolated evaluation.