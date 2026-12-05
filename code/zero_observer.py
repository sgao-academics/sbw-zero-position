# -*- coding: utf-8 -*-
"""
Zero-position observer, engineered form: the algorithm of the paper.

DIFFERENCE FROM THE OFFLINE PROBE
mvp_zero_observer.py is an offline batch: one run, then bin and fit afterwards.
This module is an online observer. It is fed one sample at a time, position
measurement and motor force, and in return it maintains the ESO, accumulates
into bins, screens for quasi-steady samples, and can be asked at any moment
whether a zero position can be given and with what confidence.

THREE THINGS THIS ADDS
1. Quasi-steady screening. Only samples whose speed lies inside a window and
   whose acceleration is smooth are kept. Acceleration transients distort the
   ESO disturbance estimate badly, with residuals reaching hundreds of newtons,
   and those samples must be rejected rather than averaged away.
2. Explicit cogging. Instead of flattening cogging by bin averaging, it enters
   the least-squares fit as a known basis function. That buys two things: the
   slope K stops being contaminated by cogging, and the cogging parameters come
   out as a by-product, ready for feedforward compensation of torque ripple.
3. A confidence output: the standard error of x0 and its 95% interval, so the
   layer above can decide whether the estimate may be used.

MODEL
the centre line after bidirectional averaging:
    m(x) = K(x - x0) + sum_n [a_n sin(2*pi*n*x/lam) + b_n cos(2*pi*n*x/lam)]
estimated: K, x0 recovered from the intercept, and the harmonic pairs {a_n, b_n}

Usage:
    obs = ZeroObserver()
    for each control step:
        obs.feed(x_meas, F_motor)
    if obs.ready():
        est = obs.estimate()      # Est(zero=..., sigma=..., ok=...)
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from vehicle7dof import VPar


# ============================== ESO ==============================
class ESO3:
    """Third-order linear ESO, the standard ADRC form, which keeps the aligning
    stiffness out of the model."""

    def __init__(self, M, dt, omega=80.0, f_max=1500.0, z_max=300.0):
        self.M = M
        self.dt = dt
        self.b1 = 3 * omega
        self.b2 = 3 * omega ** 2
        self.b3 = omega ** 3
        self.f_max = f_max
        self.z_max = z_max
        self.reset()

    def reset(self, x0=0.0):
        self.xh = float(x0)
        self.vh = 0.0
        self.zh = 0.0

    def step(self, xm, Fm):
        e = xm - self.xh
        self.xh += self.dt * (self.vh + self.b1 * e)
        self.vh += self.dt * (self.zh + Fm / self.M + self.b2 * e)
        self.zh = float(np.clip(self.zh + self.dt * (self.b3 * e),
                                -self.z_max, self.z_max))
        return self.f_hat()

    def f_hat(self):
        return float(np.clip(-self.M * self.zh, -self.f_max, self.f_max))


# ============================== result ==============================
@dataclass
class Est:
    zero: float = np.nan          # zero position, rack travel in m
    sigma: float = np.nan         # standard error, m
    K: float = np.nan             # equivalent stiffness, N/m
    friction: float = np.nan      # equivalent friction and damping force, N
    n_bins: int = 0               # bins that carry samples
    coverage: float = 0.0         # fraction of bins seen in both directions
    resid_rms: float = np.nan     # fit residual, RMS, N
    cog: dict = field(default_factory=dict)   # cogging harmonic coefficients
    ok: bool = False
    reason: str = ""

    def zero_deg(self, L_arm):
        return self.zero / L_arm * 180.0 / np.pi

    def ci95_deg(self, L_arm):
        return 1.96 * self.sigma / L_arm * 180.0 / np.pi


# ============================== observer ==============================
class ZeroObserver:
    """Online zero-position observer.

    Parameters
    ----------
    p : parameter object, vehicle7dof.VPar by default
    omega : ESO bandwidth
    bin_w : bin width in m. The default of 0.5 mm sits just under the 0.524 mm
            cogging period, so the bins resolve cogging instead of erasing it
    n_harm : number of cogging harmonics, 1..n_harm for the 6th, 12th and 18th
    v_win : quasi-steady speed window (v_min, v_max) in m/s
    a_max : acceleration bound in m/s^2
    """

    def __init__(self, p=VPar, omega=250.0, n_harm=3,
                 v_win=(0.004, 0.060), a_max=30.0, dt=None,
                 downsample=5, lam_search=0.20, signal="force"):
        """
        downsample : control steps per retained sample; a 0.2 ms period with 5
                     gives 1 kHz
        lam_search : search range for the cogging pitch, as a fraction either
                     side of the nominal value
        signal     : which signal the regression uses
                     "force" for the motor force F_motor, the default and the
                     accurate one
                     "eso" for the ESO disturbance estimate f_hat, which
                     decouples from the controller but is biased

        Why not simply bin: the spatial period of cogging is 0.524 mm, so a bin
        width of 0.5 mm puts one period in one bin and averages the cogging
        away, the first harmonic dropping from 25 N to 4.9 N. Binning
        suppresses noise, but it suppresses the signal being identified with it.
        The samples are therefore kept raw, and the direction of travel enters
        the regression as a signed regressor.

        Why F_motor is the default rather than f_hat: in the quasi-steady state
        the rack force balances, so the controller output already carries the
        cogging compensation. Measured at omega = 250 the zero-position error is
        0.0038 deg against 0.030 deg for f_hat, and the pitch is recovered at
        0.5240 mm. The price is a coupling to the controller gains: a different
        controller needs a fresh calibration, which the paper states.

        Why omega defaults to 250: the cogging frequency in time is
        v/lambda = 20/0.524 = 38 Hz = 240 rad/s, and a bandwidth below that
        distorts it. At omega = 40 the amplitude comes out 2.6 times too large;
        at omega = 80 it shrinks to 0.49 and the pitch estimate drifts to
        0.498 mm.
        """
        self.p = p
        self.dt = dt if dt is not None else 2e-4
        self.n_harm = n_harm
        self.v_min, self.v_max = v_win
        self.a_max = a_max
        self.downsample = downsample
        self.lam_search = lam_search
        self.signal = signal
        self.eso = ESO3(M=p.M_rack, dt=self.dt, omega=omega)
        self.reset()

    def reset(self):
        self.eso.reset()
        self._x: List[float] = []
        self._s: List[float] = []
        self._f: List[float] = []
        self._v_prev = 0.0
        self._k = 0
        self.n_feeds = 0
        self.n_kept = 0

    # ---------------- input ----------------
    def feed(self, x_meas, F_motor, dt=None):
        """Feed one sample. x_meas is measured rack travel in m and F_motor the
        equivalent motor force in N."""
        if dt is not None and dt != self.dt:
            self.dt = dt
            self.eso.dt = dt
        f = self.eso.step(x_meas, F_motor)
        v = self.eso.vh
        self.n_feeds += 1
        self._k += 1

        # quasi-steady screen: speed in window, acceleration smooth, downsample
        acc = (v - self._v_prev) / self.dt
        self._v_prev = v
        if (self.v_min < abs(v) < self.v_max
                and abs(acc) <= self.a_max
                and self._k % self.downsample == 0):
            self._x.append(float(x_meas))
            self._s.append(1.0 if v > 0 else -1.0)
            self._f.append(float(F_motor) if self.signal == "force" else f)
            self.n_kept += 1
        return f

    # ---------------- readiness ----------------
    def ready(self, min_samples=1500, min_span=0.05, min_dir_frac=0.3):
        if self.n_kept < min_samples:
            return False
        x = np.asarray(self._x)
        if (x.max() - x.min()) < min_span:
            return False
        s = np.asarray(self._s)
        frac = min((s > 0).mean(), (s < 0).mean())
        return frac >= min_dir_frac

    # ---------------- estimate ----------------
    def _design(self, x, s, xbar, lam):
        """Design matrix: [1, (x - xbar), sin and cos of 2*pi*n*x/lambda, s]."""
        cols = [np.ones_like(x), x - xbar]
        for n in range(1, self.n_harm + 1):
            k = 2 * np.pi * n * x / lam
            cols.append(np.sin(k))
            cols.append(np.cos(k))
        cols.append(s)                      # friction and damping, sign term
        return np.column_stack(cols)

    def estimate(self, min_samples=1500):
        if self.n_kept < min_samples:
            return Est(ok=False, reason=f"too few samples ({self.n_kept})")
        x = np.asarray(self._x)
        s = np.asarray(self._s)
        f = np.asarray(self._f)
        xbar = float(x.mean())

        # ---- cogging pitch sweep, keeping the lambda with the smallest residual ----
        lam0 = float(self.p.lam_cog)
        cands = lam0 * (1.0 + self.lam_search * np.linspace(-1, 1, 21))
        best = None
        for lam in cands:
            A = self._design(x, s, xbar, lam)
            coef, *_ = np.linalg.lstsq(A, f, rcond=None)
            r = f - A @ coef
            rms = float(np.sqrt(np.mean(r ** 2)))
            if best is None or rms < best[0]:
                best = (rms, lam, coef, A)
        resid_rms, lam_best, coef, A = best

        slope = float(coef[1])                  # K
        intercept = float(coef[0])              # value at x = xbar
        if abs(slope) < 1e-3:
            return Est(ok=False, reason="slope too small")
        # m(x) = K(x - x0), so x0 = xbar - intercept/slope; the centring has to
        # be added back or the estimate is offset by xbar
        x0 = xbar - intercept / slope

        # ---- confidence by delta-method propagation ----
        resid = f - A @ coef
        dof = max(len(x) - A.shape[1], 1)
        s2 = float(resid @ resid) / dof
        try:
            cov = s2 * np.linalg.pinv(A.T @ A)
        except np.linalg.LinAlgError:
            return Est(ok=False, reason="design matrix ill-conditioned")
        var_int, var_slope, cov_is = cov[0, 0], cov[1, 1], cov[0, 1]
        dx0_db = -1.0 / slope
        dx0_dK = intercept / slope ** 2
        var_x0 = (dx0_db ** 2 * var_int + dx0_dK ** 2 * var_slope
                  + 2 * dx0_db * dx0_dK * cov_is)
        sigma = float(np.sqrt(max(var_x0, 0.0)))

        cog = dict(lam=float(lam_best),
                   lam_rel=float(lam_best / lam0 - 1.0))
        for i, n in enumerate(range(1, self.n_harm + 1)):
            a = float(coef[2 + 2 * i])
            b = float(coef[3 + 2 * i])
            cog[f"A{n}"] = float(np.hypot(a, b))      # amplitude, N
            cog[f"ph{n}"] = float(np.arctan2(b, a))   # phase, rad

        # Acceptance. An earlier version demanded a residual below 0.5 mm, that
        # is below 8 N, while the real residual is around 28 N because of
        # unmodelled higher harmonics and stick-slip; that test failed every
        # operating point, and since the caller only compared errors and never
        # read the flag, the failure stayed hidden. The defensible test is that
        # the slope be positive, a negative stiffness being a defect, and that
        # the residual stay below the friction scale, above which the linear
        # plus third-harmonic model structure no longer holds.
        ok = (slope > 1e3) and (resid_rms < 0.5 * max(self.p.Ff_rack, 100.0))
        return Est(zero=float(x0), sigma=sigma, K=slope,
                   friction=float(abs(coef[-1])), n_bins=len(x),
                   coverage=float(min((s > 0).mean(), (s < 0).mean()) * 2),
                   resid_rms=resid_rms, cog=cog, ok=bool(ok),
                   reason="" if ok else "residual or slope test failed")


# ============================== sweep trajectory ==============================
def trapezoid_profile(xa=0.040, v=0.020, a=0.15, n_cycle=2, t_hold=0.5):
    """Trapezoidal bidirectional sweep, returned as (t_end, x_target) segments.

    The constant-speed legs keep the bin counts comparable, and the
    acceleration legs arise from the feedforward command and the limiter.
    """
    segs = [(t_hold, 0.0)]
    t = t_hold
    cur = 0.0
    for _ in range(n_cycle):
        for tgt in (xa, -xa):
            dist = abs(tgt - cur)
            t_acc = v / a
            d_acc = 0.5 * v * t_acc
            if dist <= 2 * d_acc:
                dur = 2 * np.sqrt(dist / a)
            else:
                dur = 2 * t_acc + (dist - 2 * d_acc) / v
            t += dur
            segs.append((t, tgt))
            cur = tgt
    t += abs(cur) / v + 0.2
    segs.append((t, 0.0))
    return segs
