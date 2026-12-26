"""Radar I/Q demodulation: from baseband samples to chest displacement.

Continuous-wave radar physics
-----------------------------
A CW radar transmits at carrier frequency f_c (24 GHz here, wavelength
lambda = c / f_c ~= 12.5 mm). For a target at distance d(t), the echo travels
2 d(t), so the baseband phase is

    phi(t) = 4 * pi * d(t) / lambda + phi_0

and an ideal quadrature receiver outputs I = A cos(phi), Q = A sin(phi):
the samples sit on a circle, and the chest motion is their rotation angle.

Real receivers are not ideal. DC offsets shift the circle; unequal I/Q gains
and a non-90-degree phase between the two mixers turn it into a tilted
ellipse. Both effects are affine,

    [I, Q]^T = M [cos(phi), sin(phi)]^T + c,

so fitting an ellipse to the (I, Q) cloud and applying the inverse affine map
turns it back into a circle. The phase angle is then recovered by a plain
arctangent (up to a constant offset and sign, which do not matter for heart
or breathing rate).

From phase to displacement: a phase change of 2*pi corresponds to a
round-trip path change of lambda, i.e. a one-way change of lambda / 2:

    delta_x = (delta_phi / (2 * pi)) * (lambda / 2) = delta_phi * lambda / (4 * pi)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C = 299_792_458.0          # speed of light, m/s
F_CARRIER = 24e9            # Hz
WAVELENGTH = C / F_CARRIER  # ~ 12.49 mm


@dataclass
class Ellipse:
    xc: float
    yc: float
    a: float      # semi-axis along the rotated x' direction
    b: float      # semi-axis along the rotated y' direction
    theta: float  # rotation of x' relative to x, radians


def fit_ellipse(x: np.ndarray, y: np.ndarray) -> Ellipse:
    """Direct least-squares ellipse fit (Fitzgibbon, Pilu & Fisher 1999).

    Uses the numerically stable formulation of Halir & Flusser (1998).
    Coordinates are normalised first to keep the scatter matrix well
    conditioned.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    s = max(x.std(), y.std(), 1e-12)
    xn, yn = (x - mx) / s, (y - my) / s

    D1 = np.column_stack([xn * xn, xn * yn, yn * yn])
    D2 = np.column_stack([xn, yn, np.ones_like(xn)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    M = np.array([M[2] / 2, -M[1], M[0] / 2])  # premultiply by inv(C1)
    evals, evecs = np.linalg.eig(M)
    evecs = np.real(evecs)
    cond = 4 * evecs[0] * evecs[2] - evecs[1] ** 2
    idx = np.where(cond > 0)[0]
    if idx.size == 0:
        raise ValueError("No ellipse solution: points may lie on a line")
    a1 = evecs[:, idx[0]]
    A, B, Cc = a1
    Dd, E, F = T @ a1

    # Conic centre and axes in normalised coordinates
    den = B * B - 4 * A * Cc
    x0 = (2 * Cc * Dd - B * E) / den
    y0 = (2 * A * E - B * Dd) / den
    theta = 0.5 * np.arctan2(B, A - Cc)
    ct, st = np.cos(theta), np.sin(theta)
    # Value of the conic at the centre gives the scale of the axes
    F0 = A * x0 * x0 + B * x0 * y0 + Cc * y0 * y0 + Dd * x0 + E * y0 + F
    Ap = A * ct * ct + B * ct * st + Cc * st * st
    Cp = A * st * st - B * ct * st + Cc * ct * ct
    a = np.sqrt(-F0 / Ap)
    b = np.sqrt(-F0 / Cp)
    return Ellipse(xc=x0 * s + mx, yc=y0 * s + my, a=a * s, b=b * s, theta=theta)


def correct_iq(i: np.ndarray, q: np.ndarray, ell: Ellipse | None = None) -> tuple[np.ndarray, np.ndarray, Ellipse]:
    """Map the I/Q ellipse back onto a unit circle (DC, gain and phase imbalance)."""
    if ell is None:
        ell = fit_ellipse(i, q)
    x, y = i - ell.xc, q - ell.yc
    ct, st = np.cos(ell.theta), np.sin(ell.theta)
    xr = ct * x + st * y
    yr = -st * x + ct * y
    return xr / ell.a, yr / ell.b, ell


def phase_from_iq(i: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Unwrapped arctangent phase."""
    return np.unwrap(np.arctan2(q, i))


def phase_to_displacement(phase: np.ndarray, wavelength: float = WAVELENGTH) -> np.ndarray:
    """delta_x = (delta_phi / 2 pi) * (lambda / 2); returned in metres, zero-mean."""
    disp = phase * wavelength / (4 * np.pi)
    return disp - disp.mean()


def demodulate(i: np.ndarray, q: np.ndarray, wavelength: float = WAVELENGTH,
               fit_samples: int = 200_000) -> tuple[np.ndarray, Ellipse]:
    """Full chain: ellipse fit -> imbalance correction -> arctan -> unwrap -> metres.

    The ellipse is fitted on an evenly sub-sampled copy (``fit_samples``
    points) for speed; the correction is applied to every sample.
    """
    i = np.asarray(i, float)
    q = np.asarray(q, float)
    step = max(1, len(i) // fit_samples)
    ell = fit_ellipse(i[::step], q[::step])
    ic, qc, _ = correct_iq(i, q, ell)
    return phase_to_displacement(phase_from_iq(ic, qc), wavelength), ell
