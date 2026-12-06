"""Phase counter and digital quantizer model for VCO-based ADCs.

Operating principle
-------------------
In a VCO-ADC, the continuous VCO phase is **counted** by a digital counter
that increments each time the VCO completes a full 2π oscillation cycle.
The N-bit digital output is derived from the **phase difference** between
two consecutive sampling instants:

    D[n] = round( (φ[n] - φ[n-1]) / (2π) * M )

where M = 2^N_bits is the counter modulus and φ is the accumulated phase
in radians.  This differentiation makes the architecture inherently a
first-order noise shaper — quantisation noise is **high-pass** shaped.

For a ring oscillator with N_stages inverter stages, each stage provides
one additional phase tap separated by 2π/N_stages, giving M = N_stages
transitions per VCO cycle and effectively multiplying the resolution by
N_stages without increasing the VCO frequency.

Quantization noise
------------------
Ideal quantization noise variance:

    σ²_q = (Δ/√12)² = (1/M)² / 12   [LSB²]

where Δ = 1/M is the LSB step in normalised units.

Usage
-----
>>> from vcoadc.quantizer import PhaseCounterConfig, PhaseCounter
>>> cfg = PhaseCounterConfig(N_bits=10, N_stages=8)
>>> counter = PhaseCounter(cfg)
>>> import numpy as np
>>> phi = np.array([0, 2*np.pi * 0.5, 2*np.pi * 1.3, 2*np.pi * 2.0])
>>> dout = counter.quantize(phi)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PhaseCounterConfig:
    """Configuration for the phase counter / quantizer.

    Attributes:
        N_bits:    Resolution of the digital output [bits].
        N_stages:  Number of VCO ring-oscillator stages.  Effectively
                   multiplies the phase resolution by N_stages per cycle,
                   increasing usable resolution by log2(N_stages) bits.
                   Set to 1 for a single-phase (edge-counting) counter.
        differential: If ``True``, compute differential output D[n] = C[n] − C[n-1]
                   (standard VCO-ADC output).  If ``False``, return the raw
                   accumulated count C[n] (useful for static testing).
        dither_amplitude: Optional triangular dither amplitude in LSB units
                   to reduce idle tones.  Set to 0 to disable.
    """

    N_bits: int = 10
    N_stages: int = 1
    differential: bool = True
    dither_amplitude: float = 0.0

    def __post_init__(self) -> None:
        if self.N_bits < 1:
            raise ValueError(f"N_bits must be >= 1, got {self.N_bits}")
        if self.N_stages < 1:
            raise ValueError(f"N_stages must be >= 1, got {self.N_stages}")

    @property
    def modulus(self) -> int:
        """Counter modulus M = 2^N_bits."""
        return 2**self.N_bits

    @property
    def lsb(self) -> float:
        """LSB value in normalised units (phase cycles / M)."""
        return 1.0 / self.modulus

    @property
    def effective_resolution_bits(self) -> float:
        """Effective resolution including ring-oscillator stage benefit.

        Returns:
            N_bits + log2(N_stages) [bits].
        """
        return self.N_bits + math.log2(self.N_stages)

    @property
    def quantization_noise_rms(self) -> float:
        """RMS quantization noise [LSB]."""
        return 1.0 / (math.sqrt(12.0) * self.modulus * self.N_stages)

    def __repr__(self) -> str:
        return (
            f"PhaseCounterConfig(N_bits={self.N_bits}, N_stages={self.N_stages}, "
            f"M={self.modulus}, eff_res={self.effective_resolution_bits:.2f} bits)"
        )


# ---------------------------------------------------------------------------
# Phase Counter
# ---------------------------------------------------------------------------


class PhaseCounter:
    """Phase counter / quantizer that converts VCO phase to digital output.

    The counter tracks the number of complete VCO oscillation cycles
    (and fractional cycles if N_stages > 1) within each conversion interval.

    Args:
        config: :class:`PhaseCounterConfig` instance.

    Example:
        >>> import numpy as np, math
        >>> from vcoadc.quantizer import PhaseCounterConfig, PhaseCounter
        >>> cfg = PhaseCounterConfig(N_bits=8, N_stages=4)
        >>> counter = PhaseCounter(cfg)
        >>> # Simulate 1024-sample phase trajectory
        >>> phi = np.cumsum(np.ones(1025) * 2 * np.pi * 0.1)  # 0.1 cycles/sample
        >>> dout = counter.quantize(phi)
        >>> print(dout[:5])
    """

    def __init__(self, config: PhaseCounterConfig) -> None:
        self.config = config
        self._count_history: list[int] = []

    # ------------------------------------------------------------------
    # Core quantization
    # ------------------------------------------------------------------

    def quantize(
        self,
        phase: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Convert a phase trajectory to digital output codes.

        For each sample n, the raw count is:

            C[n] = floor( φ[n] * N_stages / (2π) )  mod  M

        When *differential* is ``True``:

            D[n] = C[n] − C[n−1]   (with wrap-around handling)

        Args:
            phase: Accumulated VCO phase [rad], length N+1.
                   The extra leading sample (phase[0]) is the initial phase.
            rng:   Optional random generator for dither.

        Returns:
            Digital output array, shape (N,), dtype int32.
            * Differential mode: D[n] ∈ [−M/2, M/2)
            * Accumulation mode: C[n] ∈ [0, M)

        Raises:
            ValueError: If phase is not 1-D.
        """
        phase = np.asarray(phase, dtype=float)
        if phase.ndim != 1:
            raise ValueError(f"phase must be 1-D, got shape {phase.shape}")

        M = self.config.modulus
        S = self.config.N_stages

        # Raw cycle count (fractional cycles captured by N_stages taps)
        # C[k] = floor( φ[k] * S / (2π) )  mod M
        cycles = phase * S / (2.0 * math.pi)
        raw_count = np.floor(cycles).astype(np.int64) % M

        if self.config.dither_amplitude > 0:
            rng = rng or np.random.default_rng()
            # Triangular dither = sum of two uniforms
            dither = rng.integers(
                -round(self.config.dither_amplitude),
                round(self.config.dither_amplitude) + 1,
                size=len(raw_count),
            )
            raw_count = (raw_count + dither) % M

        if not self.config.differential:
            return raw_count[1:].astype(np.int32)

        # Differential output D[n] = (C[n] − C[n−1]) mod M (unsigned modulo count)
        diff = np.diff(raw_count.astype(np.int64)) % M
        return diff.astype(np.int32)

    # ------------------------------------------------------------------
    # Code-domain helpers
    # ------------------------------------------------------------------

    def to_voltage(
        self,
        dout: np.ndarray,
        vin_range: tuple[float, float],
    ) -> np.ndarray:
        """Convert digital output codes to estimated input voltage.

        Uses a linear mapping from the ideal code range to *vin_range*.

        Args:
            dout:      Digital output codes.
            vin_range: (v_min, v_max) corresponding to the full-scale input.

        Returns:
            Estimated voltage array, same shape as *dout*.
        """
        M = self.config.modulus * self.config.N_stages
        v_min, v_max = vin_range
        return v_min + (dout / M) * (v_max - v_min)

    def ideal_code_range(self) -> tuple[int, int]:
        """Return the ideal min and max differential output code.

        Returns:
            Tuple (d_min, d_max) in LSB units.
        """
        M = self.config.modulus
        return -M // 2, M // 2 - 1

    def __repr__(self) -> str:
        return f"PhaseCounter(config={self.config!r})"
