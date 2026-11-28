# Dual-Domain MRI Motion Quality Gate

MRI motion artifact grading and slice-level quality gating console with interactive MRI upload (NIfTI, DICOM, PNG/JPG/TIF, NumPy) using pretrained dual-stream (`DualDomainQualityGate`) and spatial baseline (`SpatialMotionClassifier`) weights.

## Features

- **Upload Custom MRI Scans:** Upload `.nii`, `.nii.gz`, `.dcm`, `.png`, `.jpg`, `.tif`, or `.npy` slices/volumes directly in the web console for immediate motion quality scoring.
- **Dual-Domain Architecture:** Combines an EfficientNet-B0 spatial stream with an instance-normalized 2D FFT log-magnitude stream via channel-wise adaptive gated fusion.
- **Ordinal Quality Triage:** Cumulative link logits predicting $P(y > 0)$ and $P(y > 1)$ across 3 clinical tiers (`ACCEPT`, `CAUTION`, `REPEAT SLICE`), mapped to a continuous quality index $Q \in [0, 1]$.
- **Explainability & Telemetry:** Spatial Grad-CAM attribution (`PhaseGhostingCAM`), Rayleigh SNR, Mortamet $QI_1$, and k-space dispersion metrics.

## Repository Structure

```text
├── checkpoints/
│   ├── dual_domain_gate.pt       # Pretrained Dual-Domain Motion Gate
│   └── spatial_baseline.pt       # Pretrained Spatial Baseline
├── showcase/
│   ├── app.py                    # FastAPI PACS quality gate console & upload API
│   └── static/                   # Astryx CSS + interactive JS controller
├── src/
│   ├── data/kspace_motion.py     # k-space phase-error transform
│   ├── metrics/ordinal_eval.py   # Ordinal scoring & volumetric sequence triage
│   ├── models/                   # DualDomainQualityGate & SpatialMotionClassifier
│   └── xai/                      # PhaseGhostingCAM & telemetry synthesis
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
uvicorn showcase.app:app --host 127.0.0.1 --port 8080
```

Open `http://127.0.0.1:8080` in your browser and upload an MRI scan or inspect the reference cohorts.
