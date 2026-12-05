# -*- coding: utf-8 -*-
"""Recursive least squares version of the zero-position observer.

Why a second implementation: ZeroObserver.estimate() solves the whole
least-squares problem each time it is called.  With ~16 000 retained samples
that takes tens of milliseconds, which is fine for an offline report and
useless for a control loop that runs at 5 kHz.  RLS updates in O(p^2) per
sample with p = 9 parameters, so the per-sample cost is a few hundred flops
and the estimate is always current rather than recomputed.

The catch, and it is worth stating plainly: RLS cannot scan the detent period
lambda, because the basis depends on lambda and a single RLS has a fixed
basis.  The workaround is to run a small bank of recursions, one per
candidate lambda, and select the one with the smallest residual.  With three
candidates the cost is still trivial and the ability to identify lambda is
preserved.

Identifiability also depends on the regressor being scaled sensibly.  The
parameter K is of order 1e4 while the harmonics are of order 1e1, so the
position column is expressed in millimetres rather than metres -- otherwise
the covariance matrix spans eight decades and the initial transient lasts
longer than the calibration sweep.
"""
import numpy as np

from vehicle7dof import VPar
from zero_observer import ESO3, Est, trapezoid_profile  # noqa: F401


class _RLS:
    """One recursion with a fixed basis."""

    __slots__ = ("lam", "theta", "P", "forget", "sse", "n", "p")

    def __init__(self, lam, n_par=9, P0=1.0e4, forget=1.0):
        self.lam = float(lam)
        self.theta = np.zeros(n_par)
        self.P = np.eye(n_par) * P0
        self.forget = float(forget)
        self.sse = 0.0
        self.n = 0
        self.p = n_par

    def update(self, phi, y):
        Pp = self.P @ phi
        den = self.forget + float(phi @ Pp)
        if den <= 0.0:
            return
        k = Pp / den
        e = y - float(phi @ self.theta)
        self.theta += k * e
        self.P = (self.P - np.outer(k, Pp)) / self.forget
        self.sse += e * e
        self.n += 1


class RLSZeroObserver:
    """Online observer: feed(x_meas, F_motor) per control step.

    The returned uncertainty is the delta-method standard error built from
    the RLS covariance, i.e. the same quantity ZeroObserver reports, so the
    two can be compared directly.
    """

    def __init__(self, p=VPar, omega=250.0, n_harm=3, dt=None,
                 v_win=(0.004, 0.060), a_max=30.0, downsample=5,
                 lam_span=0.12, n_lam=3, forget=1.0):
        self.p = p
        self.dt = dt if dt is not None else 2e-4
        self.n_harm = n_harm
        self.v_min, self.v_max = v_win
        self.a_max = a_max
        self.downsample = downsample
        self.forget = forget
        self.lams = p.lam_cog * (1.0 + lam_span * np.linspace(-1, 1, n_lam))
        self.bank = [_RLS(l, forget=forget) for l in self.lams]
        self.eso = ESO3(M=p.M_rack, dt=self.dt, omega=omega)
        self._v_prev = 0.0
        self._k = 0
        self.n_feeds = 0
        self.n_kept = 0
        self.x_lo = np.inf
        self.x_hi = -np.inf
        self.n_dir = [0, 0]

    def reset(self):
        self.eso.reset()
        self.bank = [_RLS(l, forget=self.forget) for l in self.lams]
        self._v_prev = 0.0
        self._k = 0
        self.n_feeds = 0
        self.n_kept = 0
        self.x_lo, self.x_hi = np.inf, -np.inf
        self.n_dir = [0, 0]

    # ------------------------------------------------------------------ phi
    def _phi(self, x_mm, s, lam):
        k1 = 2.0 * np.pi * x_mm / (lam * 1e3)
        phi = np.empty(9)
        phi[0] = 1.0
        phi[1] = x_mm
        for i in range(3):
            n = i + 1
            phi[2 + 2 * i] = np.sin(n * k1)
            phi[3 + 2 * i] = np.cos(n * k1)
        phi[8] = s
        return phi

    # ----------------------------------------------------------------- feed
    def feed(self, x_meas, F_motor):
        if self.n_feeds == 0:
            self.eso.reset()
        f = self.eso.step(x_meas, F_motor)
        v = self.eso.vh
        self.n_feeds += 1
        self._k += 1

        acc = (v - self._v_prev) / self.dt
        self._v_prev = v
        if not (self.v_min < abs(v) < self.v_max):
            return f
        if abs(acc) > self.a_max:
            return f
        if self._k % self.downsample:
            return f

        s = 1.0 if v > 0 else -1.0
        x_mm = x_meas * 1e3
        for st in self.bank:
            st.update(self._phi(x_mm, s, st.lam), F_motor)
        self.n_kept += 1
        self.n_dir[0 if s > 0 else 1] += 1
        self.x_lo = min(self.x_lo, x_meas)
        self.x_hi = max(self.x_hi, x_meas)
        return f

    # ------------------------------------------------------------- estimate
    def ready(self, min_samples=1500, min_span=0.05, min_dir_frac=0.3):
        if self.n_kept < min_samples:
            return False
        if (self.x_hi - self.x_lo) < min_span:
            return False
        tot = max(sum(self.n_dir), 1)
        return min(self.n_dir) / tot >= min_dir_frac

    def estimate(self):
        best = min(self.bank, key=lambda st: st.sse / max(st.n, 1))
        th = best.theta
        # y = a0' + K*x_mm + harmonics + c*s,  so the zero is -a0'/K
        K_mm = float(th[1])                      # N per mm
        a0 = float(th[0])
        if abs(K_mm) < 1e-3:
            return Est(ok=False, reason="slope too small")
        x0_mm = -a0 / K_mm
        K = K_mm * 1e3                           # N per m

        resid = best.sse / max(best.n - best.p, 1)
        P = best.P
        # delta method on x0 = -a0/K, with the parameter covariance s2*P
        d_a0 = -1.0 / K_mm
        d_K = a0 / (K_mm ** 2)
        var = (d_a0 ** 2 * P[0, 0] + d_K ** 2 * P[1, 1]
               + 2 * d_a0 * d_K * P[0, 1]) * resid
        sigma = float(np.sqrt(max(var, 0.0))) * 1e-3     # back to metres

        cog = dict(lam=float(best.lam), lam_rel=float(best.lam / self.p.lam_cog - 1))
        for i in range(3):
            a = float(th[2 + 2 * i])
            b = float(th[3 + 2 * i])
            cog["A%d" % (i + 1)] = float(np.hypot(a, b))
            cog["ph%d" % (i + 1)] = float(np.arctan2(b, a))

        tot = max(sum(self.n_dir), 1)
        return Est(zero=x0_mm * 1e-3, sigma=sigma, K=K,
                   friction=float(abs(th[8])), n_bins=best.n,
                   coverage=float(2.0 * min(self.n_dir) / tot),
                   resid_rms=float(np.sqrt(max(resid, 0.0))), cog=cog,
                   ok=bool(abs(K) > 1e3))
