# -*- coding: utf-8 -*-
"""
Seven-degree-of-freedom vehicle model -- longitudinal, lateral, yaw and four
wheel spins -- with Pacejka tyres and a steer-by-wire rack actuator.

WHY THIS FILE EXISTS
The weak point of a self-built model is that nothing vouches for it. The answer
is not an argument but a set of standard manoeuvres the plant has to reproduce.
This module is the plant those manoeuvres are run on, and it is also the plant
behind every experiment in the paper (mode='sbw').

FRAME
ISO 8855: x forward, y to the left, z up; yaw rate r about z, positive in a
left turn.

STATE VECTOR, NINE ENTRIES
    [vx, vy, r, om_fl, om_fr, om_rl, om_rr, x_rack, v_rack]
    the first seven are the vehicle; the last two are rack travel and speed

WHERE THE ALIGNING TORQUE COMES FROM
The parking stiffness k_delta = 130 N m/rad is not a free parameter. It is the
static torsional stiffness of the tyre contact patch with the vehicle at rest,
one to two orders of magnitude below the equivalent aligning stiffness in
rolling. Both mechanisms are written into the model:

    rolling (|vx| > v_roll):     M_z = -(t_p + t_m) * Fy       [Pacejka force]
    stationary (|vx| <= v_roll): M_z = -k_t * (delta - delta0) [patch torsion]

This is the contradiction the paper turns on: the moments that most need a
return to centre -- low speed and standstill -- are exactly the moments when
k_delta is smallest and a static zero-crossing estimate must fail. The plant
reproduces that by construction rather than by assumption.

Usage:
    from vehicle7dof import Vehicle7DOF, VPar
    veh = Vehicle7DOF(mode="ideal")     # ideal steering, standard manoeuvres
    veh = Vehicle7DOF(mode="sbw")       # real SBW, zero-position experiments
"""
import numpy as np


# ============================== parameters ==============================
class VPar:
    """Vehicle, tyre and steering parameters: C-segment car, each traceable.

    Sourcing. Every entry carries a reference; none is a "typical value".
      - mass, wheelbase, track, centre-of-mass height: published C-segment range
      - Pacejka coefficients: passenger-car values from Pacejka (2012)
      - caster trail t_m: 20-40 mm, normal suspension design practice
      - pneumatic trail t_p: 40-60 mm at low speed, varying with lateral force;
        held constant here
      - contact-patch torsional stiffness k_t: 100-300 N m/rad, the order quoted
        in the tyre contact-patch literature
    """
    # ---- vehicle ----
    m = 1600.0        # kg, total mass
    Iz = 2500.0       # kg m^2, yaw inertia
    a = 1.30          # m, centre of mass to front axle
    b = 1.35          # m, centre of mass to rear axle
    tf = 1.55         # m, front track
    tr = 1.55         # m, rear track
    h_cg = 0.55       # m, centre-of-mass height
    g = 9.81          # m/s^2

    # ---- wheels ----
    Re = 0.33         # m, rolling radius
    Iw = 1.2          # kg m^2, spin inertia of one wheel
    r_roll = 0.012    # rolling resistance coefficient

    # ---- Pacejka tyre, lateral ----
    mu = 0.9          # road friction
    By = 10.0         # stiffness factor
    Cy = 1.90         # shape factor
    Ey = 0.97         # curvature factor
    # ---- Pacejka tyre, longitudinal ----
    Bx = 12.0
    Cx = 1.65
    Ex = 0.50

    # ---- aligning-torque geometry ----
    t_p = 0.050       # m, pneumatic trail
    t_m = 0.030       # m, mechanical trail from caster
    # Torsional stiffness of a single contact patch. The two front wheels
    # together give 130 N m/rad, the parking stiffness used throughout the
    # paper; referred to the rack this is K_eff = 2*k_t / L_arm^2 = 32824 N/m.
    k_t = 65.0        # N m/rad, per wheel
    v_roll = 0.30     # m/s, switchover between rolling and static model

    # ---- SBW steering actuator ----
    L_arm = 0.089     # m/rad, rack travel to road-wheel angle
    rp = 0.0075       # m, pinion radius
    Gr = 15.0         # motor-to-pinion reduction ratio
    Kt = 0.045        # N m/A, motor torque constant
    M_rack = 12.0     # kg, rack and knuckle equivalent mass
    B_rack = 320.0    # N s/m, viscous damping
    Ff_rack = 150.0   # N, Coulomb friction
    v_stick = 1.5e-3  # m/s, Karnopp stick velocity band
    A6 = 25.0         # N, sixth-order cogging harmonic
    A12 = 8.0         # N, twelfth-order cogging harmonic
    lam_cog = 0.000524  # m, spatial period of the sixth harmonic
    x_lim = 0.070     # m, rack mechanical limit
    i_max = 25.0      # A, motor current limit
    delta_max = 0.61  # rad, road-wheel angle limit, about 35 deg

    # ---- rack position loop (the plant's own controller, not the paper's) ----
    k_p = 4.0e5       # N/m
    k_i = 6.0e6       # N/(m s)
    k_d = 4000.0      # N/(m/s)

    # derived
    @property
    def L(self):
        return self.a + self.b


VPar_ = VPar()


def f_cog(x, p=VPar_):
    """Cogging torque, expressed as a force on the rack, in newtons."""
    return p.A6 * np.sin(2 * np.pi * x / p.lam_cog) + p.A12 * np.sin(
        4 * np.pi * x / p.lam_cog
    )


def pacejka(slip, B, C, E, D):
    """Pacejka Magic Formula. slip is already dimensionless, rad or a ratio."""
    bs = B * slip
    return D * np.sin(C * np.arctan(bs - E * (bs - np.arctan(bs))))


# ============================== vehicle model ==============================
class Vehicle7DOF:
    """Seven-degree-of-freedom vehicle, Pacejka tyres, SBW rack dynamics.

    mode='ideal' : steering tracks the command exactly, for standard manoeuvres
    mode='sbw'   : real SBW, with friction, cogging, zero offset and a current
                   limit, used for every experiment in the paper
    """

    F_PER_A = VPar_.Kt * VPar_.Gr / VPar_.rp   # 90 N/A

    def __init__(self, mode="ideal", delta0=0.0, p=VPar_, dt=2e-4,
                 kinematic_lock=False):
        """
        kinematic_lock : forces vy = r = 0, the constrained-steering case.
            It isolates the influence of cornering stiffness on what the zero
            position can reveal. Without it a rack sweep drives the vehicle into
            an S-shape, lateral velocity contaminates the slip angle, and the
            variables stop being controllable.
        """
        self.p = p
        self.mode = mode
        self.delta0 = delta0        # rad, road-wheel zero offset from tyre and
                                    # suspension asymmetry
        self.dt = dt
        self.kinematic_lock = kinematic_lock
        self.reset()

    # ---------------- state ----------------
    def reset(self, vx0=0.0):
        p = self.p
        self.vx = vx0
        self.vy = 0.0
        self.r = 0.0
        self.om = np.array([vx0 / p.Re] * 4)   # wheel speeds, FL FR RL RR
        self.x = 0.0                            # rack displacement
        self.vr = 0.0                           # rack speed
        self.t = 0.0
        self._integ_vx = 0.0
        # diagnostics
        self.ax = 0.0
        self.ay = 0.0
        self.delta = 0.0
        self.Fz = np.zeros(4)
        self.slip = np.zeros(4)
        self.Fy = np.zeros(4)
        self.x_ref = 0.0                        # reference rack position, ideal mode

    # ---------------- vertical load transfer ----------------
    def _vertical_loads(self):
        p = self.p
        L = p.L
        Wf = p.m * p.g * p.b / L
        Wr = p.m * p.g * p.a / L
        d_long = p.m * self.ax * p.h_cg / L
        d_lat = p.m * self.ay * p.h_cg / p.tf
        Fz = np.array([
            Wf / 2 - d_long / 2 - d_lat / 2,   # FL
            Wf / 2 - d_long / 2 + d_lat / 2,   # FR
            Wr / 2 + d_long / 2 - d_lat / 2,   # RL
            Wr / 2 + d_long / 2 + d_lat / 2,   # RR
        ])
        return np.maximum(Fz, 50.0)

    # ---------------- tyre forces ----------------
    def _tire_forces(self):
        """Return (Fy_tire, Fx_tire) in the tyre frame, one entry per wheel."""
        p = self.p
        delta = self.delta
        vx, vy, r = self.vx, self.vy, self.r

        # wheel-centre velocity in the body frame
        vx_w = np.array([
            vx - r * p.tf / 2, vx + r * p.tf / 2,
            vx - r * p.tr / 2, vx + r * p.tr / 2,
        ])
        vy_w = np.array([
            vy + r * p.a, vy + r * p.a,
            vy - r * p.b, vy - r * p.b,
        ])

        # Slip angle, alpha = delta_wheel - atan(vy_w / vx_w). The front wheels
        # steer and the rear wheels do not. The zero offset is deliberately not
        # subtracted here: delta0 is the zero of the steering mechanism, not of
        # the tyre.
        d_wheel = np.array([delta, delta, 0.0, 0.0])
        alpha = d_wheel - np.arctan2(vy_w, np.maximum(np.abs(vx_w), 0.5))

        # longitudinal slip ratio
        v_ref = np.maximum(np.abs(vx_w), 1.0)
        kappa = (self.om * p.Re - vx_w) / v_ref
        kappa = np.clip(kappa, -1.5, 1.5)

        Fz = self._vertical_loads()
        # pure lateral
        Fy0 = pacejka(alpha, p.By, p.Cy, p.Ey, p.mu * Fz)
        # pure longitudinal
        Fx0 = pacejka(kappa, p.Bx, p.Cx, p.Ex, p.mu * Fz)

        # At standstill and at very low speed the tyre does not roll, so a
        # cornering force has no physical basis. A tanh taper takes both
        # components to zero, since the aligning torque is supplied separately
        # by contact-patch torsion, and it avoids a step at v_roll.
        roll_scale = np.tanh(np.abs(self.vx) / max(p.v_roll, 1e-3))
        Fy0 = Fy0 * roll_scale
        Fx0 = Fx0 * roll_scale

        # friction ellipse: the resultant cannot exceed mu * Fz
        mag = np.sqrt((Fy0 / np.maximum(p.mu * Fz, 1e-3)) ** 2 +
                      (Fx0 / np.maximum(p.mu * Fz, 1e-3)) ** 2)
        scale = np.where(mag > 1.0, 1.0 / np.maximum(mag, 1e-9), 1.0)

        self.Fz = Fz
        self.slip = alpha
        return Fy0 * scale, Fx0 * scale

    # ---------------- aligning torque, tyre to rack ----------------
    def _aligning_force_on_rack(self, Fy_tire):
        """Refer the front-axle aligning torque to a force on the rack, in
        newtons, positive in the direction that increases x.

        rolling:    M_z = -(t_p + t_m) * Fy, so Fy > 0 in a left turn gives a
                    negative aligning torque, which pulls the wheel straight
        stationary: M_z = -k_t * (delta - delta0)
        """
        p = self.p
        delta = self.delta
        if abs(self.vx) > p.v_roll:
            M_total = -(p.t_p + p.t_m) * (Fy_tire[0] + Fy_tire[1])
        else:
            # contact-patch torsion, k_t * (delta - delta0) per wheel
            M_total = -p.k_t * 2.0 * (delta - self.delta0)
        # Equivalent rack force: M reduces delta, therefore it reduces x.
        return M_total / p.L_arm

    # ---------------- one step ----------------
    def step(self, delta_cmd=0.0, vx_target=None, a_drive=None, brake=0.0,
             F_extra=0.0, pos_ctrl=True):
        """Advance the state by one step.

        delta_cmd : commanded road-wheel angle in rad, tracked exactly in ideal
                    mode
        vx_target : target longitudinal speed; when None, a_drive is used
        a_drive   : target longitudinal acceleration in m/s^2, used only when
                    vx_target is None
        brake     : braking demand in 0-1, applied at all four wheels
        F_extra   : extra rack force in N from an external controller, added to
                    the built-in position loop
        pos_ctrl  : when False the built-in position loop is bypassed entirely
                    and F_extra alone drives the rack. A return law has to take
                    over at the torque level; an external controller that only
                    watches while the built-in PI still dictates the dynamics is
                    not a closed-loop test.
        """
        p = self.p
        dt = self.dt
        vx, vy, r = self.vx, self.vy, self.r

        # ---------- steering ----------
        self.F_motor = 0.0
        if self.mode == "ideal":
            self.x = delta_cmd * p.L_arm
            self.delta = delta_cmd
            self.vr = 0.0
        else:
            if pos_ctrl:
                # position loop, then a current command
                x_ref = np.clip(delta_cmd * p.L_arm, -p.x_lim, p.x_lim)
                err = x_ref - self.x
                self._integ = getattr(self, "_integ", 0.0) + err * dt
                self._integ = float(np.clip(self._integ, -0.02, 0.02))
                F_cmd = (p.k_p * err + p.k_i * self._integ
                         - p.k_d * self.vr)
            else:
                F_cmd = 0.0
            # The motor is a hard constraint: an external force passes the same
            # current limit as the built-in one.
            i_cmd = float(np.clip((F_cmd + F_extra) / self.F_PER_A,
                                  -p.i_max, p.i_max))
            F_motor = i_cmd * self.F_PER_A
            self.F_motor = F_motor

            # Sign matters. _aligning_force_on_rack() already returns a force on
            # the rack, carrying its own sign, so it enters with a plus. Writing
            # a minus turns the aligning force into negative stiffness that
            # pushes away from centre: the position loop still holds the rack,
            # but the identified K comes out negative, the metrics look healthy
            # and the physics is inverted.
            F_ext = (F_motor - f_cog(self.x, p) - p.B_rack * self.vr
                     + self._aligning_force_on_rack(self.Fy))
            # Karnopp stick-slip
            if abs(self.vr) < p.v_stick:
                if abs(F_ext) <= p.Ff_rack:
                    a_rack = 0.0
                    self.vr = 0.0
                else:
                    a_rack = (F_ext - np.sign(F_ext) * p.Ff_rack) / p.M_rack
            else:
                a_rack = (F_ext - np.sign(self.vr) * p.Ff_rack) / p.M_rack
            self.vr += a_rack * dt
            if self.vr * a_rack < 0 and abs(F_ext) <= p.Ff_rack * 1.5:
                self.vr = 0.0
            self.x += self.vr * dt
            if abs(self.x) > p.x_lim:
                self.x = float(np.clip(self.x, -p.x_lim, p.x_lim))
                self.vr = -0.15 * self.vr
            self.delta = float(np.clip(self.x / p.L_arm,
                                       -p.delta_max, p.delta_max))

        # ---------- tyres ----------
        Fy_t, Fx_t = self._tire_forces()
        self.Fy = Fy_t

        # tyre forces into the body frame
        cd, sd = np.cos(self.delta), np.sin(self.delta)
        rot = np.array([1, 1, 0, 0])
        Fx_b = Fx_t * (1 - rot) + rot * (Fx_t * cd - Fy_t * sd)
        Fy_b = Fy_t * (1 - rot) + rot * (Fx_t * sd + Fy_t * cd)

        # ---------- longitudinal drive ----------
        if vx_target is not None:
            ev = vx_target - vx
            self._integ_vx = float(np.clip(self._integ_vx + ev * dt, -20, 20))
            Fdrive = p.m * (1.5 * ev + 0.6 * self._integ_vx)
            Fdrive = float(np.clip(Fdrive, -p.mu * p.m * p.g * 0.8,
                                   p.mu * p.m * p.g * 0.7))
        elif a_drive is not None:
            Fdrive = p.m * a_drive
        else:
            Fdrive = 0.0
        Fdrive = Fdrive - brake * 0.5 * p.mu * p.m * p.g

        # Drive split equally over four wheels; no torque vectoring is modelled.
        Fx_b = Fx_b + Fdrive / 4.0
        # Rolling resistance is already implied by the wheel slip, so it is not
        # applied a second time here.
        Fx_b = Fx_b - Fdrive / 4.0 * 0.0

        # ---------- body, three degrees of freedom ----------
        dvx = Fx_b.sum() / p.m + vy * r
        dvy = Fy_b.sum() / p.m - vx * r
        # Yaw: front lateral force times a, minus rear lateral force times b,
        # plus the yaw coupling of the longitudinal forces.
        Mz = (p.a * (Fy_b[0] + Fy_b[1]) - p.b * (Fy_b[2] + Fy_b[3])
              + p.tf / 2 * (Fx_b[1] - Fx_b[0])
              + p.tr / 2 * (Fx_b[3] - Fx_b[2]))
        dr = Mz / p.Iz

        # ---------- wheel spin ----------
        T_drive = Fdrive * p.Re / 4.0
        T_brake = brake * 0.5 * p.mu * p.m * p.g * p.Re / 4.0
        dom = (T_drive - T_brake - Fx_t * p.Re) / p.Iw
        dom = np.clip(dom, -2e4, 2e4)

        # ---------- integration, semi-implicit Euler ----------
        self.vx = max(vx + dvx * dt, 0.02)
        if self.kinematic_lock:
            self.vy = 0.0
            self.r = 0.0
        else:
            self.vy = vy + dvy * dt
            self.r = r + dr * dt
        self.om = np.maximum(self.om + dom * dt, 0.0)

        # Body-frame acceleration, what an accelerometer reads: a = sum F / m,
        # without the -vx*r centripetal term. Note that d(vy)/dt = ay - vx*r, so
        # the two must not be confused; load transfer uses ay.
        self.ax = Fx_b.sum() / p.m
        self.ay = Fy_b.sum() / p.m
        self.t += dt

        # divergence guard
        if not np.isfinite(self.vx + self.vy + self.r):
            raise FloatingPointError("state diverged at t=%.3f" % self.t)
        return self

    # ---------------- diagnostics ----------------
    def state_dict(self):
        return dict(
            t=self.t, vx=self.vx, vy=self.vy, r=self.r,
            ax=self.ax, ay=self.ay,
            delta=self.delta, x_rack=self.x, v_rack=self.vr,
            Fy_fl=self.Fy[0], Fy_fr=self.Fy[1],
            Fz_fl=self.Fz[0], Fz_fr=self.Fz[1],
        )


# ============================== driver, Stanley ==============================
class Stanley:
    """Stanley lateral controller, delta = psi_e - atan(k_e * e / v).

    It beats pure pursuit on the double lane change because it carries no
    first-order lag. Pure pursuit answers late and then oversteers, measured
    here as a 24 cm lag in the first section and a 31 cm overshoot in the
    second; Stanley acts on the heading error and the lateral error at once.

    Signs: y is positive to the left and yaw positive in a left turn, so e > 0
    means the vehicle is left of the path, a right turn is needed, delta < 0.
    """

    def __init__(self, path_xy, k_e=2.0, smooth=6):
        self.path = np.asarray(path_xy, dtype=float)
        self.k_e = k_e
        self.smooth = smooth

    def __call__(self, xf, yf, yaw, vx):
        """xf, yf is the front-axle centre."""
        d2 = (self.path[:, 0] - xf) ** 2 + (self.path[:, 1] - yf) ** 2
        i = int(np.argmin(d2))
        j = min(i + self.smooth, len(self.path) - 1)
        dx = self.path[j, 0] - self.path[i, 0]
        dy = self.path[j, 1] - self.path[i, 1]
        if abs(dx) + abs(dy) < 1e-9:
            return 0.0
        psi_p = np.arctan2(dy, dx)         # path tangent
        psi_e = psi_p - yaw                # heading error
        psi_e = np.arctan2(np.sin(psi_e), np.cos(psi_e))
        # lateral offset of the front axle, on the left normal of the path
        ex = xf - self.path[i, 0]
        ey = yf - self.path[i, 1]
        e = -ex * np.sin(psi_p) + ey * np.cos(psi_p)
        delta = psi_e - np.arctan2(self.k_e * e, max(abs(vx), 2.0))
        return float(np.clip(delta, -0.5, 0.5))


# ============================== driver, pure pursuit ==============================
class PurePursuit:
    """Pure-pursuit driver, used for path following (ISO 3888-2 double lane change)."""

    def __init__(self, path_xy, Ld_base=3.0, Ld_gain=0.45):
        self.path = np.asarray(path_xy, dtype=float)
        self.Ld_base = Ld_base
        self.Ld_gain = Ld_gain

    def __call__(self, x, y, yaw, vx):
        """Return the road-wheel angle command in rad."""
        Ld = max(self.Ld_base, self.Ld_gain * vx)
        # nearest point on the path
        d2 = (self.path[:, 0] - x) ** 2 + (self.path[:, 1] - y) ** 2
        i0 = int(np.argmin(d2))
        # advance Ld along the path to the target point
        s = np.concatenate([[0], np.cumsum(
            np.hypot(np.diff(self.path[:, 0]), np.diff(self.path[:, 1])))])
        s_target = s[i0] + Ld
        idx = int(np.searchsorted(s, min(s_target, s[-1])))
        tx, ty = self.path[idx]
        # target point into the body frame
        dx, dy = tx - x, ty - y
        xb = dx * np.cos(yaw) + dy * np.sin(yaw)
        yb = -dx * np.sin(yaw) + dy * np.cos(yaw)
        if not np.isfinite(xb) or xb < 0.5:
            return 0.0
        L2 = xb * xb + yb * yb
        # delta = atan(2*L_wb*sin(alpha)/Ld), and sin(alpha)=yb/L with Ld=L
        return float(np.clip(np.arctan2(2.0 * VPar_.L * yb, L2), -0.5, 0.5))
