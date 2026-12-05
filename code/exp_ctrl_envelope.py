# -*- coding: utf-8 -*-
"""Closed-loop envelope of the return-to-centre law.

The first submission supported the law with one episode: a sweep starting at
+20 mm, homing to the true zero.  One episode cannot answer the question a
chassis engineer asks first, which is not "does it work" but "over what region
does it work, and what happens outside it".  This driver maps that region.

Two blocks.

  A  grid over the initial offset (both signs, 1 to 11 degrees), the rack
     friction (50 to 400 N) and the contact-patch stiffness (45 to 90 N m/rad),
     at the nominal sampling period.  This is the convergence map.

  B  the sampling period and the sensor noise, at a fixed 5 degree offset.
     Both enter the loop rather than the estimator, so neither is covered by
     the observer-side sweeps: a coarse period delays the damping term and a
     noisy position measurement makes the saturating spring chatter.

Reported per episode: settling time to a 2 % band, overshoot past the target,
the peak-to-peak ripple over the last half second, the peak motor current and
whether it saturated, and the number of sign changes of the error in the last
second, which is what distinguishes "settled with ripple" from a limit cycle.

Output: results/ctrl_envelope.json
"""
import sys
import parallel  # noqa: F401,E402  (single-threaded BLAS, must precede numpy)
import copy
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from paths import RESULTS
from vehicle7dof import Vehicle7DOF, VPar, VPar_
from rtc_control import ReturnToCentre

OUT = str(RESULTS)
DEG = 180.0 / np.pi
L = VPar_.L_arm
I_MAX = VPar_.i_max
F_PER_A = Vehicle7DOF.F_PER_A

T_SIM = 3.0
REQ_DEG = 0.5
# A rack that ends within the requirement but keeps chattering is not a
# return-to-centre law; 0.05 deg is twice the observed detent ripple.
QUIET_DEG = 0.05
# The observer reports |c| = 177 N, which holds friction and damping together;
# applying it verbatim over-compensates, so the law uses 85 % of it.  This is
# the same constant as verify_rtc.py and has to stay that way, otherwise the
# envelope and the headline episode describe different controllers.
FF_FRICTION = 0.85 * 177.0


DELTA0_DEG = -4.5          # the uneven tyre/suspension rest angle, paper baseline
X_TRUE = float(np.deg2rad(DELTA0_DEG) * L)   # -6.99 mm: where straight ahead is


def episode(job):
    tag, offset_deg, Ff, kt, dt_ms, noise_um, seed, use_pi, tau, ff_eps = job
    p = copy.copy(VPar_)
    p.Ff_rack = float(Ff)
    p.k_t = float(kt)
    dt = float(dt_ms) * 1e-3
    veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(DELTA0_DEG), p=p, dt=dt)
    veh.reset(vx0=0.0)
    # The offset is where the rack starts *relative to straight ahead*; the
    # true zero itself stays at delta0.  Starting at x0 = delta0 * L would put
    # the rack on the zero and there would be nothing to return from.
    x0 = X_TRUE + np.deg2rad(offset_deg) * L
    veh.x = float(x0)
    veh.vr = 0.0
    veh.delta = float(x0 / L)

    # ff_eps is the width of the friction term's tanh.  At its default of
    # 8e-5 m it is narrower than a realistic position-noise level, so the term
    # becomes a bang-bang switch driven by noise rather than by the error.
    rtc = ReturnToCentre(zero=X_TRUE, sigma=3e-6, cog=None,
                         Ff_hat=FF_FRICTION, L_arm=p.L_arm,
                         ff_eps=float(ff_eps))
    rtc_target = X_TRUE

    rng = np.random.default_rng(1000 + int(seed))
    sigma_x = float(noise_um) * 1e-6
    n = int(T_SIM / dt)
    xs = np.empty(n)
    Fs = np.empty(n)
    v_filt = 0.0
    a_filt = dt / (float(tau) + dt) if tau > 0 else 0.0
    x_prev_meas = float(x0)
    for i in range(n):
        if use_pi:
            # the platform's own position loop, given the true zero: the most
            # favourable reference case, so that the comparison is not won by
            # handing the baseline a worse set point
            veh.step(delta_cmd=float(rtc_target / p.L_arm), vx_target=0.0,
                     pos_ctrl=True)
        else:
            x_meas = veh.x + (0.0 if sigma_x == 0 else rng.normal(0.0, sigma_x))
            # Velocity is differenced from the measured position, so position
            # noise is amplified by 1/dt before it reaches the damping term: at
            # 50 um and 0.2 ms that is 0.25 m/s of pure noise, which the 3200
            # N s/m damping turns into 800 N.  Both the raw and the filtered
            # variant are run, because the raw one is what a first
            # implementation does and the difference is the finding.
            v_raw = (x_meas - x_prev_meas) / dt
            x_prev_meas = x_meas
            if tau > 0:
                v_filt += a_filt * (v_raw - v_filt)
                v_use = v_filt
            else:
                v_use = v_raw
            F = rtc(x_meas, v_use)
            veh.step(vx_target=0.0, F_extra=F, pos_ctrl=False)
        xs[i] = veh.x
        Fs[i] = veh.F_motor

    e = xs - rtc_target
    # settling to 2 % of the initial displacement
    e0 = abs(e[0])
    inside = np.abs(e) < 0.02 * e0
    idx = np.where(~inside)[0]
    if len(idx) == 0:
        t_set = 0.0
    elif idx[-1] + 1 >= n:
        t_set = float("nan")
    else:
        t_set = float(idx[-1] + 1) * dt

    # The 2 % band scales with the initial displacement, so it hides how long a
    # large sweep takes.  The acceptance band does not scale: it is the 0.5 deg
    # the law has to meet, and the time to enter it is the number a chassis
    # engineer would quote.
    band = (REQ_DEG / DEG) * L
    ok_req = np.abs(e) < band
    idx2 = np.where(~ok_req)[0]
    if len(idx2) == 0:
        t_req = 0.0
    elif idx2[-1] + 1 >= n:
        t_req = float("nan")
    else:
        t_req = float(idx2[-1] + 1) * dt

    travel = -np.sign(e[0])
    over = float(np.max((xs - rtc_target) * travel))
    tail = xs[-int(0.5 / dt):]
    e_tail = e[-int(1.0 / dt):]
    n_cross = int(np.sum(np.diff(np.sign(e_tail[np.abs(e_tail) > 1e-7])) != 0))
    peak_F = float(np.max(np.abs(Fs)))
    err_deg = float(e[-1] / L * DEG)
    p2p_deg = float((tail.max() - tail.min()) / L * DEG)
    return dict(tag=tag, offset_deg=float(offset_deg), Ff=float(Ff),
                k_t=float(kt), dt_ms=float(dt_ms), noise_um=float(noise_um),
                use_pi=bool(use_pi), tau_v_s=float(tau),
                ff_eps_mm=float(ff_eps) * 1e3,
                err_deg=err_deg, t_settle_s=t_set, t_req_s=t_req,
                overshoot_deg=float(over / L * DEG),
                tail_p2p_deg=p2p_deg, n_cross=n_cross,
                peak_F_N=peak_F, peak_I_A=float(peak_F / F_PER_A),
                saturated=bool(peak_F / F_PER_A >= 0.995 * I_MAX),
                x_min_mm=float(xs.min() * 1e3), x_max_mm=float(xs.max() * 1e3),
                hit_limit=bool(max(abs(xs.min()), abs(xs.max())) > p.x_lim),
                # Three separate verdicts, because they answer different
                # questions.  "ok_err" is the requirement: did it end up within
                # half a degree.  "quiet" is whether it is still moving: a rack
                # that sits 0.02 deg off but chatters at 1 deg is not a valid
                # centring law.  "converged" needs both.
                # A 2 % band of a 1 deg offset is 0.02 deg, which is smaller
                # than the friction residual itself, so the settling time is
                # undefined there for reasons that have nothing to do with the
                # law.  Convergence is therefore judged on the requirement and
                # on stillness, and t_settle is reported only where the band is
                # wider than the residual.
                ok_err=bool(abs(err_deg) < REQ_DEG),
                quiet=bool(p2p_deg < QUIET_DEG),
                converged=bool(abs(err_deg) < REQ_DEG and p2p_deg < QUIET_DEG))


def build_jobs():
    jobs = []
    k = 0
    # ---- A: convergence map ------------------------------------------------
    for d in (-11, -8, -5, -3, -1, 1, 3, 5, 8, 11):
        for Ff in (50.0, 100.0, 150.0, 250.0, 400.0):
            for kt in (45.0, 65.0, 90.0):
                jobs.append(("A", d, Ff, kt, 0.2, 5.0, k, False, 0.0, 8e-5))
                k += 1
    # ---- B: sensor noise, sampling period and the two remedies -------------
    # (tau, ff_eps): none, velocity smoothing only, both, both again with a
    # wider friction term.  Keeping them separate shows which noise path each
    # one closes.
    remedies = [(0.0, 8e-5), (0.010, 8e-5), (0.010, 5e-4), (0.020, 5e-4)]
    for noise in (50.0, 200.0, 500.0):
        for dtms in (0.2, 1.0):
            for Ff in (150.0, 400.0):
                for tau, eps in remedies:
                    jobs.append(("B", 5.0, Ff, 65.0, dtms, noise, k, False,
                                 tau, eps))
                    k += 1
    # ---- C: the platform's own PI position loop, for reference ------------
    for d in (5.0, 11.0):
        for Ff in (150.0, 400.0):
            jobs.append(("C", d, Ff, 65.0, 0.2, 5.0, k, True, 0.0, 8e-5))
            k += 1
    return jobs


def summarise(rows, tag):
    sel = [r for r in rows if r["tag"] == tag]
    if not sel:
        return {}
    err = np.array([r["err_deg"] for r in sel])
    p2p = np.array([r["tail_p2p_deg"] for r in sel])
    ts = np.array([r["t_settle_s"] for r in sel], dtype=float)
    tr = np.array([r["t_req_s"] for r in sel], dtype=float)
    over = np.array([r["overshoot_deg"] for r in sel])
    ncr = np.array([r["n_cross"] for r in sel])
    return dict(
        n=len(sel),
        frac_converged=float(np.mean([r["converged"] for r in sel])),
        frac_ok_err=float(np.mean([r["ok_err"] for r in sel])),
        frac_quiet=float(np.mean([r["quiet"] for r in sel])),
        abs_err_median=float(np.median(np.abs(err))),
        abs_err_max=float(np.max(np.abs(err))),
        p2p_median=float(np.median(p2p)), p2p_max=float(np.max(p2p)),
        t_settle_median=float(np.nanmedian(ts)) if np.isfinite(ts).any() else None,
        t_req_median=float(np.nanmedian(tr)) if np.isfinite(tr).any() else None,
        t_req_max=float(np.nanmax(tr)) if np.isfinite(tr).any() else None,
        overshoot_median=float(np.median(over)),
        overshoot_max=float(np.max(over)),
        n_cross_max=int(ncr.max()),
        frac_saturated=float(np.mean([r["saturated"] for r in sel])),
        frac_hit_limit=float(np.mean([r["hit_limit"] for r in sel])))


def main():
    jobs = build_jobs()
    t0 = time.perf_counter()
    rows = []
    with Pool(parallel.NW) as pool:
        for i, r in enumerate(pool.imap(episode, jobs, chunksize=2), 1):
            rows.append(r)
            if i % 40 == 0:
                print("  %3d / %d  %.0f s" % (i, len(jobs), time.perf_counter() - t0),
                      flush=True)
    # Every dimension that distinguishes two jobs has to be in the key.  The B
    # block has four variants per (noise, dt, friction) cell, so leaving tau and
    # ff_eps out leaves their order to the arrival order of imap_unordered --
    # which differs between runs and makes the package report a mismatch that
    # is not there.
    rows.sort(key=lambda r: (r["tag"], r["offset_deg"], r["Ff"], r["k_t"],
                             r["dt_ms"], r["noise_um"], r["tau_v_s"],
                             r["ff_eps_mm"]))
    wall = time.perf_counter() - t0

    out = dict(summary={}, rows=rows)
    for tag in ("A", "B", "C"):
        out["summary"][tag] = summarise(rows, tag)

    # Which of the two noise paths each remedy closes.  Velocity smoothing
    # cannot help the friction term, because that term switches on the position
    # error itself; separating them is the point of this table.
    bgrid = {}
    for r in rows:
        if r["tag"] != "B":
            continue
        bgrid.setdefault("%.0f|%.1f|%.0f" % (r["noise_um"], r["dt_ms"], r["Ff"]),
                         []).append((r["tau_v_s"], r["ff_eps_mm"], r["quiet"],
                                     r["tail_p2p_deg"]))
    out["summary"]["B_by_fix"] = {}
    for k, v in sorted(bgrid.items()):
        cells = {}
        for tau, eps in sorted({(t, e) for t, e, _, _ in v}):
            q = [x[2] for x in v if x[0] == tau and x[1] == eps]
            pp = [x[3] for x in v if x[0] == tau and x[1] == eps]
            cells["tau%.0fms_eps%.2fmm" % (tau * 1e3, eps)] = dict(
                quiet=float(np.mean(q)), p2p_max=float(max(pp)))
        out["summary"]["B_by_fix"][k] = cells

    # the region that converges, as a function of the two plant quantities that
    # move most in service: friction and stiffness
    grid = {}
    for r in rows:
        if r["tag"] != "A":
            continue
        key = "%.0f|%.0f" % (r["Ff"], r["k_t"])
        grid.setdefault(key, []).append(
            (r["offset_deg"], r["converged"], r["t_settle_s"]))
    out["summary"]["A_grid"] = {
        k: dict(n=len(v), frac=float(np.mean([c for _, c, _ in v])),
                max_offset_ok=float(max([abs(d) for d, c, _ in v if c],
                                        default=0.0)))
        for k, v in sorted(grid.items())}
    out["summary"]["wall_clock_s"] = float(wall)

    p = os.path.join(OUT, "ctrl_envelope.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    print("\n--- return-to-centre envelope, %d episodes, %.0f s ---"
          % (len(rows), wall))
    for tag, name in (("A", "convergence map (dt 0.2 ms, noise 5 um)"),
                      ("B", "noise, dt and velocity smoothing"),
                      ("C", "platform PI position loop, reference")):
        s = out["summary"][tag]
        if not s:
            continue
        print("\n[%s] %s" % (tag, name))
        print("   within 0.5 deg %.0f%%   quiet (<0.05 deg p2p) %.0f%%   both %.0f%%"
              % (100 * s["frac_ok_err"], 100 * s["frac_quiet"],
                 100 * s["frac_converged"]))
        print("   |err| median %.4f max %.4f deg"
              % (s["abs_err_median"], s["abs_err_max"]))
        print("   t to 0.5 deg median %s s (max %s)   overshoot median %.3f max %.3f deg"
              % ("-" if s["t_req_median"] is None
                 else "%.3f" % s["t_req_median"],
                 "-" if s["t_req_max"] is None else "%.3f" % s["t_req_max"],
                 s["overshoot_median"], s["overshoot_max"]))
        print("   ripple p2p median %.4f max %.4f deg   worst sign changes %d"
              % (s["p2p_median"], s["p2p_max"], s["n_cross_max"]))
        print("   current saturated on %.0f%% of runs   hit limit on %.0f%%"
              % (100 * s["frac_saturated"], 100 * s["frac_hit_limit"]))

    print("\nmax offset that converges, by (friction, stiffness):")
    for k, v in out["summary"]["A_grid"].items():
        print("   Ff %4s N  k_t %3s   %.0f%% of 10 offsets, up to %+.0f deg"
              % (k.split("|")[0], k.split("|")[1], 100 * v["frac"],
                 v["max_offset_ok"]))
    print("\nworst ripple (p2p, deg) by repair; tau in ms, ff_eps in mm:")
    for k, v in out["summary"]["B_by_fix"].items():
        noise, dtms, Ff = k.split("|")
        cells = "  ".join("%-22s %.3f" % (key.replace("_", " "), d["p2p_max"])
                          for key, d in v.items())
        print("   noise %3s um dt %3s ms Ff %3s N | %s"
              % (noise, dtms, Ff, cells))
    print("\nsaved", p)


if __name__ == "__main__":
    main()
