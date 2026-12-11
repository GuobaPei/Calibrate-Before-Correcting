"""Calibrate the degradation, then correct: test-time adaptation for
spatial-spectral fusion.

Reference implementation of the calibrate-then-correct interface: a
test-time wrapper that fits the degradation operator from the observation
residual and then corrects the frozen backbone's output through it.
"""

__version__ = "1.0.0"
