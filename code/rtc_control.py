# -*- coding: utf-8 -*-
"""Return-to-centre (RTC) control for a hand-wheel-free steer-by-wire system.

WHAT "CENTRE" MEANS -- and why the obvious answer is wrong
==========================================================
The question "should the law return the rack to the mechanical zero, or to
the angle the driver wants?" is a false dilemma, and treating it as one is
where most of the design errors in this area come from.  The two quantities
live in different spaces:

    driver intent   delta_drv   -- an angle the driver asks for
    mechanical zero x0          -- where "straight ahead" physically is

The map between them is exactly the calibration the observer produces,

    x_ref = x0_hat + L_arm * delta_drv .                                  (1)

So *both* terms are needed, always.  Setting delta_drv = 0 gives pure
centring; setting delta_drv to a non-zero value gives tracking.  A law that
only centres is a law that ignores the driver; a law that only tracks
inherits the zero-position error as a permanent pull.  Equation (1) is the
whole argument, and it is why the observer has to be finished before the law
is designed: x0_hat is not a tuning constant, it is an input.

Two further decisions follow from the physics rather than from taste.

1.  The torque curve is a *saturating* spring, not a proportional one.
    A conventional column has a self-aligning torque that rises with steer
    angle and then flattens as the tyre saturates; reproducing that shape is
    what makes an electric system feel like a mechanical one.  A linear
    spring feels progressively artificial at large angles and, worse,
    produces a large restoring force when the driver is deliberately holding
    a steady turn.

2.  Confidence must be able to switch the law off.  A stiff centring law
    driven by a zero position that is wrong by four degrees does not merely
    stop working, it actively steers the vehicle.  The mitigations are graded
    rather than binary:

        sigma <= sigma_ok       full centring
        sigma_ok < sigma < max  centring faded linearly to zero
        sigma >= sigma_max      damping only, hold position, alert driver

    The last state is deliberately not called "soft centring": centring
    softly towards a wrong reference is still centring towards a wrong
    reference, and the driver would experience a persistent pull with no
    explanation.  Holding position and asking for a recalibration is the
    honest failure mode.

Detent feedforward is included because the observer already produces the
detent harmonics, and because a 25 N detent inside a 150 N friction band is
the dominant source of steady-state ripple once the loop is closed.  The
identified amplitude is only about 62% of the truth (Sec. 4), so the gain is
applied at that fraction: the compensation reduces ripple, it does not
cancel it.
"""
import numpy as np

from vehicle7dof import VPar, f_cog

DEG = 180.0 / np.pi


class ReturnToCentre:
    """Torque-level return-to-centre law.

    Parameters
    ----------
    zero   : float   estimated zero position (m).  *Not* a tuning constant.
    sigma  : float   its standard error (m), used for gain scheduling.
    K      : float   identified stiffness (N/m); informational, not used.
    cog    : dict    detent harmonics {lam, A1, ph1, A2, ph2, ...} or None.
    F_max  : float   plateau of the saturating spring (N).
    d_sat  : float   angle scale of the saturation (m of rack travel).
    b      : float   damping (N s / m).
    """

    def __init__(self, zero, sigma, K=None, cog=None, L_arm=VPar.L_arm,
                 F_max=1200.0, d_sat=3.0e-3, b=3000.0, ff_gain=0.62,
                 Ff_hat=0.0, ff_eps=8.0e-5, sigma_ok_deg=0.05,
                 sigma_max_deg=2.0):
        self.zero = float(zero)
        self.sigma = float(sigma)
        self.K = K
        self.cog = cog
        self.L = float(L_arm)
        self.F_max = float(F_max)
        self.d_sat = float(d_sat)
        self.b = float(b)
        self.ff_gain = float(ff_gain)
        # Friction feedforward.  A proportional spring alone cannot beat dry
        # friction: inside |e| < F_f/(F_max/d_sat) the command is below the
        # breakaway force and the rack simply does not move.  On this platform
        # that dead band is 150 N / 4e5 N/m = 0.375 mm, i.e. 0.24 deg, which is
        # five times the accuracy the observer delivers.  Adding a term of the
        # size the observer already measures removes the dead band without an
        # integrator, and therefore without wind-up or the limit cycle that an
        # integrator produces when it sits behind stick-slip.
        self.Ff_hat = float(Ff_hat)
        self.ff_eps = float(ff_eps)
        # Uncertainty thresholds, expressed as steer-angle equivalents so they
        # mean something to a chassis engineer.
        self.sigma_ok = np.deg2rad(sigma_ok_deg) * self.L
        self.sigma_max = np.deg2rad(sigma_max_deg) * self.L

    # ------------------------------------------------------------------ gain
    def gain(self):
        """Centring authority in [0, 1].  1 = full, 0 = hold position."""
        s = self.sigma
        if s <= self.sigma_ok:
            return 1.0
        if s >= self.sigma_max:
            return 0.0
        return float((self.sigma_max - s) / (self.sigma_max - self.sigma_ok))

    def target(self, delta_drv=0.0):
        """Equation (1): mechanical zero plus driver intent."""
        return self.zero + self.L * float(delta_drv)

    # ----------------------------------------------------------------- force
    def detent(self, x):
        """Identified detent force at rack position x (N)."""
        if not self.cog:
            return 0.0
        lam = self.cog["lam"]
        k1 = 2 * np.pi * x / lam
        out = 0.0
        for n in (1, 2, 3):
            key = "A%d" % n
            if key in self.cog:
                out += self.cog[key] * np.sin(n * k1 + self.cog["ph%d" % n])
        return float(out)

    def __call__(self, x, v, delta_drv=0.0):
        """Motor force command (N) for the given rack state."""
        g = self.gain()
        F = -self.b * v                       # damping is always on
        if g > 0.0:
            e = x - self.target(delta_drv)
            # saturating (tyre-like) spring: linear near centre, flat far away
            F += -g * self.F_max * np.tanh(e / self.d_sat)
            # friction breakaway, same sign as the spring, active only over a
            # very short distance so that it does not modify the far-field law
            if self.Ff_hat > 0.0:
                F += -g * self.Ff_hat * np.tanh(e / self.ff_eps)
        if self.cog is not None:
            # Cancel what the observer can see of the detent.  The gear is on
            # the force balance with a minus sign (see vehicle7dof.step), so a
            # positive motor contribution is what removes it.  Note this only
            # matters when the rack is free to move: a position loop that has
            # already stalled the rack has nothing left for a 15 N term to do.
            F += self.ff_gain * self.detent(x)
        return float(F)


# ---------------------------------------------------------------------------
def make_from_estimate(est, L_arm=VPar.L_arm, **kw):
    """Build a law directly from a ZeroObserver estimate."""
    cog = dict(est.cog) if getattr(est, "cog", None) else None
    return ReturnToCentre(est.zero, est.sigma, K=est.K, cog=cog,
                          L_arm=L_arm, **kw)


if __name__ == "__main__":
    # smoke test: a nominal law should command ~0 at its own target
    p = VPar
    rtc = ReturnToCentre(zero=0.0, sigma=1e-6, cog=None)
    print("gain at tiny sigma:", rtc.gain())
    print("F at target      :", rtc(x=0.0, v=0.0))
    print("F at +2 mm       :", rtc(x=2e-3, v=0.0))
    print("F at -2 mm       :", rtc(x=-2e-3, v=0.0))
    print("small-signal k   :", rtc.F_max / rtc.d_sat, "N/m")
    rtc2 = ReturnToCentre(zero=0.0, sigma=np.deg2rad(1.0) * p.L_arm)
    print("gain at 1 deg sigma:", rtc2.gain())
    rtc3 = ReturnToCentre(zero=0.0, sigma=np.deg2rad(5.0) * p.L_arm)
    print("gain at 5 deg sigma:", rtc3.gain(), "-> holds position")
    print("true detent at 0.2mm:", f_cog(0.2e-3))
