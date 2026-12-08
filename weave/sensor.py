"""CAUWT-style even Gaussian circular PSF and phase decimation.

No block mean, interpolation, spectral smoothing, automatic shape crop, or data
I/O occurs here. This primitive does not upgrade any method to formal readiness.
"""
from __future__ import annotations
import numpy as np


class CircularGaussianDecimation:
    def __init__(self, height, width, *, scale=4, kernel_size=8, sigma=2.0, phase=None):
        if any(type(x) is not int or x < 1 for x in (height, width, scale, kernel_size)):
            raise ValueError("positive integer geometry required")
        if height % scale or width % scale or min(height, width) < kernel_size or sigma <= 0:
            raise ValueError("PSF and sampling must fit the original native grid")
        phase = (scale // 2, scale // 2) if phase is None else tuple(phase)
        if len(phase) != 2 or any(type(x) is not int or x < 0 or x >= scale for x in phase):
            raise ValueError("explicit sampling phase must lie inside one scale cell")
        self.height, self.width, self.scale = height, width, scale
        self.kernel_size, self.sigma, self.phase = kernel_size, float(sigma), phase
        axis = np.arange(kernel_size, dtype=np.float64) - (kernel_size - 1) / 2.0
        taps = np.exp(-(axis * axis) / (2.0 * sigma * sigma))
        if kernel_size % 2 == 0:
            # The selected author calls cv2.getGaussianKernel with even size8.
            # OpenCV sets both central samples to exp(0), unlike the common
            # half-pixel-centered analytic Gaussian. Retain its exact recipe.
            middle = kernel_size // 2
            taps[middle - 1:middle + 1] = 1.0
        taps /= taps.sum()
        self.psf = np.outer(taps, taps)
        embedded = np.zeros((height, width), dtype=np.float64)
        embedded[:kernel_size, :kernel_size] = self.psf
        # pypher/Matlab psf2otf: zero-pad, then shift by -floor(size/2).
        embedded = np.roll(embedded, -(kernel_size // 2), axis=0)
        embedded = np.roll(embedded, -(kernel_size // 2), axis=1)
        self.otf = np.fft.fft2(embedded)

    def forward(self, value):
        array = np.asarray(value)
        if array.ndim != 3 or array.shape[:2] != (self.height, self.width):
            raise ValueError("original HWC HR grid required")
        if np.iscomplexobj(array) or not np.isfinite(array).all():
            raise ValueError("finite real arrays required")
        blurred = np.fft.ifft2(np.fft.fft2(array, axes=(0, 1)) *
                              self.otf[..., None], axes=(0, 1)).real
        py, px = self.phase
        return blurred[py::self.scale, px::self.scale]

    def adjoint(self, value):
        array = np.asarray(value)
        if array.ndim != 3 or array.shape[:2] != (self.height // self.scale, self.width // self.scale):
            raise ValueError("original HWC LR grid required")
        if np.iscomplexobj(array) or not np.isfinite(array).all():
            raise ValueError("finite real arrays required")
        embedded = np.zeros((self.height, self.width, array.shape[-1]), dtype=np.float64)
        py, px = self.phase
        embedded[py::self.scale, px::self.scale] = array
        return np.fft.ifft2(np.fft.fft2(embedded, axes=(0, 1)) *
                           self.otf.conj()[..., None], axes=(0, 1)).real

    def torch_forward(self, value):
        import torch
        if value.ndim != 4 or value.shape[-2:] != (self.height, self.width):
            raise ValueError("original NCHW HR grid required")
        otf = torch.as_tensor(self.otf, device=value.device,
            dtype=torch.complex128 if value.dtype == torch.float64 else torch.complex64)
        blurred = torch.fft.ifft2(torch.fft.fft2(value) * otf).real
        py, px = self.phase
        return blurred[..., py::self.scale, px::self.scale]

    def torch_adjoint(self, value):
        import torch
        if value.ndim != 4 or value.shape[-2:] != (self.height // self.scale, self.width // self.scale):
            raise ValueError("original NCHW LR grid required")
        embedded = value.new_zeros(*value.shape[:-2], self.height, self.width)
        py, px = self.phase
        embedded[..., py::self.scale, px::self.scale] = value
        otf = torch.as_tensor(self.otf.conj().copy(), device=value.device,
            dtype=torch.complex128 if value.dtype == torch.float64 else torch.complex64)
        return torch.fft.ifft2(torch.fft.fft2(embedded) * otf).real

    def metadata(self):
        return {"operator": "circular_even_gaussian_point_decimation", "height": self.height,
            "width": self.width, "scale": self.scale, "kernel_size": self.kernel_size,
            "sigma": self.sigma, "phase": list(self.phase), "spectral_smoothing": False,
            "boundary": "circular", "PSF_center_rule": "psf2otf_minus_floor_half",
            "even_kernel_samples": "OpenCV_getGaussianKernel_two_central_unit_samples"}
