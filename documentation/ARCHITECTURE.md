# Project architecture and flow

```mermaid
flowchart LR
  A[NASA C-MAPSS train/test/RUL text files] --> B[Schema validation and RUL labeling]
  B --> C[Per-engine trailing-window features]
  C --> D[Engine-wise train/validation split]
  D --> E[Linear Regression baseline and Random Forest]
  E --> F[Saved model and validation metrics]
  B --> G[Cycle-domain filters, trend statistics and FFT]
  F --> H[Terminal test-engine prediction]
  H --> I[Official test RUL comparison and metrics]
  C --> J[Isolation Forest exploratory flags]
  F --> K[Streamlit dashboard]
  I --> K
  G --> K
  J --> K
```

## Flowchart notes

The full model is fitted only after engine-disjoint validation comparison. The published NASA test file is held out from fitting and used once for final test evaluation. Dashboard startup only reads saved artifacts. The anomaly detector is an unsupervised aid for reviewing unusual feature vectors and is not interpreted as a fault diagnosis.
