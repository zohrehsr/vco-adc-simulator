"""INL, DNL, and static non-linearity analysis for VCO-ADCs.

Definitions (IEEE Std 1241-2010)
---------------------------------
* **DNL** (Differential Non-Linearity): deviation of each code-step width
  from the ideal 1 LSB step, measured at the static transfer curve.

      DNL[k] = (W[k] - W_ideal) / W_ideal = W[k] / (Vfs / M) - 1   [LSB]

* **INL** (Integral Non-Linearity): cumulative sum of DNL errors.

      INL[k] = Σ_{i=0}^{k} DNL[i]   [LSB]

  Equivalently, INL is the vertical distance between the actual transfer
  curve and the best-fit (or endpoint) straight line.

* **Missing codes**: any code k where DNL[k] ≤ −1 LSB (step width = 0).

For a VCO-ADC the dominant DNL / INL source is the **non-linear tuning
curve** f(Vc) — a non-constant Kvco causes unequal frequency steps per
LSB of digital output, which maps directly to INL.

Polynomial non-linearity
------------------------
The VCO tuning curve is modelled as:

    f(Vc) = f0 + Kvco*Vc + α2*Vc² + α3*Vc³

This creates a systematic INL with a characteristic shape:
* α2 ≠ 0  → parabolic INL, strong H2 distortion
* α3 ≠ 0  → S-shaped INL, strong H3 distortion

Usage
-----
>>> from vcoadc.nonlinearity import compute_inl_dnl, polynomial_nonlinearity
>>> import numpy as np
>>> vin = np.linspace(-1.0, 1.0, 2048)
>>> dout_actual  = polynomial_nonlinearity(vin, alpha2=0.1, alpha3=-0.05)
>>> result = compute_inl_dnl(dout_actual, N_bits=10)
>>> print(f"INL peak = {result.inl_peak_lsb:.2f} LSB")
>>> print(f"DNL peak = {result.dnl_peak_lsb:.2f} LSB")
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------


@dataclass
class INLDNLResult:
    """Static linearity metrics for a VCO-ADC.

    Attributes:
        dnl:            DNL array [LSB], length = M (number of codes).
        inl:            INL array [LSB], length = M.
        dnl_peak_lsb:   Maximum absolute DNL [LSB].
        inl_peak_lsb:   Maximum absolute INL [LSB].
        missing_codes:  List of code indices where DNL <= -1 LSB.
        code_edges:     Input voltages at each code transition [V].
        N_bits:         ADC resolution [bits].
        M:              Number of codes = 2^N_bits.
    """

    dnl: np.ndarray
    inl: np.ndarray
    dnl_peak_lsb: float
    inl_peak_lsb: float
    missing_codes: list[int]
    code_edges: np.ndarray
    N_bits: int
    M: int

    def summary(self) -> str:
        """Return a formatted summary string."""
        lines = [
            "=" * 44,
            "  Static Linearity (INL / DNL)",
            "=" * 44,
            f"  Resolution   : {self.N_bits} bits  (M = {self.M})",
            f"  INL peak     : {self.inl_peak_lsb:>+8.3f} LSB",
            f"  DNL peak     : {self.dnl_peak_lsb:>+8.3f} LSB",
            f"  Missing codes: {len(self.missing_codes)}",
        ]
        if self.missing_codes:
            lines.append(f"    at codes: {self.missing_codes[:10]}...")
        lines.append("=" * 44)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"INLDNLResult(INL_peak={self.inl_peak_lsb:+.3f} LSB, "
            f"DNL_peak={self.dnl_peak_lsb:+.3f} LSB, "
            f"missing={len(self.missing_codes)}, N_bits={self.N_bits})"
        )


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------


def compute_inl_dnl(
    dout: np.ndarray,
    N_bits: int,
    vin: np.ndarray | None = None,
    vin_range: tuple[float, float] = (-1.0, 1.0),
    use_endpoint_fit: bool = True,
) -> INLDNLResult:
    """Compute INL and DNL from an ADC transfer curve (code histogram method).

    This function uses the **histogram (code density) method**:
    1. Apply a full-scale ramp (or use the provided *dout* from a ramp sweep).
    2. Count how many input samples map to each output code (histogram).
    3. Normalise the histogram to get the width of each code bin in LSB units.
    4. DNL[k] = (bin_width[k] - 1) [LSB]; INL[k] = cumulative sum of DNL.

    Args:
        dout:             Digital output codes from a full-scale ramp sweep.
                          Should span the full input range, monotonically.
        N_bits:           ADC resolution.
        vin:              Optional corresponding input voltages [V].
                          Used to compute code-edge voltages.
        vin_range:        (v_min, v_max) full-scale input range [V].
        use_endpoint_fit: If ``True``, apply endpoint fit to INL (subtract
                          the straight line from code 0 to code M-1).
                          If ``False``, INL is the raw cumulative DNL.

    Returns:
        :class:`INLDNLResult` with all static linearity metrics.

    Example:
        >>> import numpy as np
        >>> from vcoadc.nonlinearity import compute_inl_dnl
        >>> vin = np.linspace(-1.0, 1.0, 100000)
        >>> dout = np.round((vin + 1.0) / 2.0 * (1024 - 1)).astype(int)
        >>> result = compute_inl_dnl(dout, N_bits=10, vin=vin)
        >>> print(result.summary())
    """
    dout = np.asarray(dout, dtype=np.int64)
    M = 2**N_bits

    # Clamp codes to valid range [0, M-1]
    dout_clamped = np.clip(dout, 0, M - 1)

    # Code histogram: count occurrences of each code
    hist, _ = np.histogram(dout_clamped, bins=M, range=(-0.5, M - 0.5))

    # Ideal bin width in counts
    ideal_width = len(dout) / M

    # DNL[k] = hist[k] / ideal_width - 1  [LSB]
    dnl = hist.astype(float) / ideal_width - 1.0

    # INL = cumulative sum of DNL (integral from code 0)
    inl = np.cumsum(dnl)

    if use_endpoint_fit:
        # Remove the linear trend (endpoint straight line) from INL
        n_codes = len(inl)
        idx = np.arange(n_codes, dtype=float)
        slope = (inl[-1] - inl[0]) / (n_codes - 1)
        inl = inl - (inl[0] + slope * idx)

    # Code edges (transition voltages)
    v_min, v_max = vin_range
    code_edges = np.linspace(v_min, v_max, M + 1)
    if vin is not None and len(vin) == len(dout):
        # Estimate from actual data: edge[k] = average of last vin at code k-1
        # and first vin at code k
        code_edges_data = np.empty(M + 1)
        code_edges_data[0] = v_min
        code_edges_data[-1] = v_max
        for k in range(1, M):
            mask = dout_clamped == k
            if np.any(mask):
                code_edges_data[k] = float(np.min(vin[mask]))
            else:
                code_edges_data[k] = code_edges[k]
        code_edges = code_edges_data

    # Missing codes
    missing = [int(k) for k in range(M) if dnl[k] <= -1.0]

    return INLDNLResult(
        dnl=dnl,
        inl=inl,
        dnl_peak_lsb=float(np.max(np.abs(dnl))),
        inl_peak_lsb=float(np.max(np.abs(inl))),
        missing_codes=missing,
        code_edges=code_edges,
        N_bits=N_bits,
        M=M,
    )


# ---------------------------------------------------------------------------
# Polynomial non-linearity model
# ---------------------------------------------------------------------------


def polynomial_nonlinearity(
    vin: np.ndarray,
    N_bits: int = 10,
    vin_range: tuple[float, float] = (-1.0, 1.0),
    alpha2: float = 0.0,
    alpha3: float = 0.0,
    alpha4: float = 0.0,
) -> np.ndarray:
    """Apply polynomial non-linearity to generate a distorted ADC transfer curve.

    The normalised input x = (vin − v_mid) / (v_half_range) is passed through:

        y(x) = x + α2·x² + α3·x³ + α4·x⁴

    and then mapped to integer output codes in [0, 2^N_bits − 1].

    This function is primarily used for testing INL/DNL computation and for
    visualising the effect of tuning non-linearity on ADC static performance.

    Args:
        vin:       Input voltage array [V].
        N_bits:    ADC resolution [bits].
        vin_range: (v_min, v_max) full-scale range.
        alpha2:    Second-order coefficient (even distortion, H2).
        alpha3:    Third-order coefficient (odd distortion, H3).
        alpha4:    Fourth-order coefficient (H4).

    Returns:
        Integer code array, shape same as *vin*, dtype int32.

    Example:
        >>> import numpy as np
        >>> from vcoadc.nonlinearity import polynomial_nonlinearity, compute_inl_dnl
        >>> vin = np.linspace(-1.0, 1.0, 50000)
        >>> dout = polynomial_nonlinearity(vin, N_bits=10, alpha3=-0.1)
        >>> result = compute_inl_dnl(dout, N_bits=10, vin=vin)
        >>> print(f"INL peak = {result.inl_peak_lsb:.3f} LSB")
    """
    vin = np.asarray(vin, dtype=float)
    v_min, v_max = vin_range
    v_half = (v_max - v_min) / 2.0
    v_mid = (v_max + v_min) / 2.0

    # Normalise to [-1, +1]
    x = (vin - v_mid) / v_half

    # Apply polynomial distortion
    y = x + alpha2 * x**2 + alpha3 * x**3 + alpha4 * x**4

    # Clip to avoid exceeding full-scale
    y = np.clip(y, -1.0, 1.0)

    # Map to code range [0, M-1]
    M = 2**N_bits
    codes = np.round((y + 1.0) / 2.0 * (M - 1)).astype(np.int32)
    return np.clip(codes, 0, M - 1)


def inl_from_alpha(
    alpha2: float,
    alpha3: float,
    N_bits: int,
    n_points: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytically estimate the INL curve shape from polynomial coefficients.

    Returns the normalised INL profile (in LSB) as a function of the
    normalised input x ∈ [−1, +1].

    For a VCO-ADC with tuning non-linearity coefficients α2 and α3:

        INL(x) ≈ (α2/2) · x² + (α3/4) · x³  [normalised]

    scaled by M/2 to convert to LSB units.

    Args:
        alpha2:   Second-order non-linearity coefficient [normalised].
        alpha3:   Third-order non-linearity coefficient [normalised].
        N_bits:   Resolution [bits], used to scale INL to LSB.
        n_points: Number of points in the INL curve.

    Returns:
        Tuple (x, inl_lsb) where x ∈ [−1, +1] and inl_lsb is in [LSB].
    """
    M = 2**N_bits
    x = np.linspace(-1.0, 1.0, n_points)
    # Integral of distortion from x=0: INL(x) = integral of d(alpha*x^k)/dx
    inl_norm = alpha2 * x**2 / 2.0 + alpha3 * x**3 / 4.0
    # Remove endpoint linear trend
    inl_norm -= np.linspace(inl_norm[0], inl_norm[-1], n_points)
    inl_lsb = inl_norm * M / 2.0
    return x, inl_lsb
