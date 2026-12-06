"""VCO-ADC Simulator — Public API.

A behavioral simulator for Voltage-Controlled Oscillator based
Analog-to-Digital Converters (VCO-ADCs), covering open-loop and
conceptual closed-loop architectures with realistic non-idealities.

Modules
-------
vco          : VCO behavioral model (tuning, non-linearity, phase noise)
quantizer    : Phase counter / digital quantizer model
nonlinearity : INL, DNL, polynomial distortion, static transfer curve
noise        : Phase noise, thermal noise, jitter models
adc          : Top-level VCO-ADC simulation (open-loop)
plotting     : Figures: transfer curve, INL/DNL, FFT, phase noise PSD

Typical usage
-------------
>>> from vcoadc import VCOADCConfig, simulate_vco_adc
>>> cfg = VCOADCConfig(
...     f0=500e6, Kvco=100e6, fs=1e6, N_bits=10,
...     vin_range=(-1.0, 1.0),
... )
>>> result = simulate_vco_adc(cfg, vin=0.3)
>>> print(f"Digital output: {result.dout}")
>>> print(f"ENOB: {result.enob:.2f} bits")
"""

__version__ = "0.1.0"

from .adc import VCOADCConfig, VCOADCResult, simulate_vco_adc, sweep_transfer_curve
from .noise import NoiseParams, phase_noise_psd, rms_jitter_from_phase_noise
from .nonlinearity import INLDNLResult, compute_inl_dnl, polynomial_nonlinearity
from .quantizer import PhaseCounter, PhaseCounterConfig
from .vco import VCOConfig, VCOState, VCOTuningCurve, simulate_vco_phase

__all__ = [
    "__version__",
    # VCO
    "VCOConfig",
    "VCOState",
    "VCOTuningCurve",
    "simulate_vco_phase",
    # Quantizer
    "PhaseCounterConfig",
    "PhaseCounter",
    # Nonlinearity
    "INLDNLResult",
    "compute_inl_dnl",
    "polynomial_nonlinearity",
    # Noise
    "NoiseParams",
    "phase_noise_psd",
    "rms_jitter_from_phase_noise",
    # ADC top-level
    "VCOADCConfig",
    "VCOADCResult",
    "simulate_vco_adc",
    "sweep_transfer_curve",
]
