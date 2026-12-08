# WEAVE

**WEAVE: Observation-Guided Whole-Spectrum Assembly for Hyperspectral Image Fusion**

PyTorch implementation of WEAVE.

## Installation

```bash
python -m pip install -e .
```

Use `weave.build_model` for the main model and `weave.multiscale.build` for the CAVE scale variants. Both take a sensor specification and spectral response matrix. Call the returned model with low-resolution hyperspectral and high-resolution multispectral tensors in NCHW format.

[MIT License](LICENSE)
