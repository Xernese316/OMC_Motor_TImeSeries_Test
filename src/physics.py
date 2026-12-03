"""Exact Python replica of Modelica.Thermal.HeatTransfer.Examples.Motor (MSL 4.x),
used as the 'truth' to generate data and score ROMs. All temperatures in degC.

  Cw dTw/dt = Pw*(1 + alpha*(Tw - Tref)) - G*(Tw - Tc)
  Cc dTc/dt = Pc + G*(Tw - Tc) - Gc*(Tc - Tamb)
Inputs are zero-order-hold on a DT grid (same as CombiTimeTable ConstantSegments).
"""
import numpy as np

DT = 10.0  # s, ROM sample time
NOMINAL = dict(Cw=2500.0, Cc=25000.0, G=10.0, Gc=25.0, alpha=3.03e-3, Tref=95.0, free_conv=False)
# training input ranges (ROM is only trusted inside these)
RANGES = dict(Pw=(0.0, 1200.0), Pc=(0.0, 700.0), Tamb=(0.0, 40.0))


def _rhs(x, u, p):
    Tw, Tc = x
    Pw, Pc, Ta = u
    dT = Tc - Ta
    if p["free_conv"]:  # natural convection: h ~ dT^0.25, scaled so Gc=25 W/K at dT=40 K
        Gc = p["Gc"] * (max(abs(dT), 0.1) / 40.0) ** 0.25
    else:
        Gc = p["Gc"]
    q = p["G"] * (Tw - Tc)
    return np.array([(Pw * (1 + p["alpha"] * (Tw - p["Tref"])) - q) / p["Cw"],
                     (Pc + q - Gc * dT) / p["Cc"]])


def simulate(U, x0, p=None, sub=20):
    """U: (N,3) inputs [Pw W, Pc W, Tamb degC] held over each DT step. Returns X: (N+1,2) [Tw, Tc]."""
    p = {**NOMINAL, **(p or {})}
    X = np.empty((len(U) + 1, 2)); X[0] = x0
    h = DT / sub
    x = np.array(x0, float)
    for k, u in enumerate(U):
        for _ in range(sub):  # RK4, h=0.5 s << fastest time constant (~250 s)
            k1 = _rhs(x, u, p); k2 = _rhs(x + h/2*k1, u, p)
            k3 = _rhs(x + h/2*k2, u, p); k4 = _rhs(x + h*k3, u, p)
            x = x + h/6*(k1 + 2*k2 + 2*k3 + k4)
        X[k + 1] = x
    return X


# ---------- input profiles ----------
def t_grid(T_end):
    return np.arange(0.0, T_end, DT)


def original_losses(t, low=100.0, high=1000.0, t_low=360.0, period=600.0, core=500.0):
    tm = np.mod(t, period)
    return np.where(tm < t_low, low, high), np.full_like(t, core)


def aprbs(rng, n, lo, hi, hold=(6, 200)):
    """Amplitude-modulated pseudo-random binary signal: random levels, random hold lengths (in steps)."""
    out = np.empty(n); i = 0
    while i < n:
        L = rng.integers(*hold); out[i:i+L] = rng.uniform(lo, hi); i += L
    return out


def training_set(seed, n_seq, T_end=20000.0):
    rng = np.random.default_rng(seed)
    n = int(T_end / DT); U, X = [], []
    for _ in range(n_seq):
        u = np.stack([aprbs(rng, n, *RANGES["Pw"]), aprbs(rng, n, *RANGES["Pc"]),
                      aprbs(rng, n, *RANGES["Tamb"], hold=(30, 500))], 1)
        x0 = rng.uniform(0, 120, 2)
        U.append(u); X.append(simulate(u, x0))
    return np.array(U), np.array(X)


def test_cases():
    """Held-out scenarios. Each: (inputs U, x0, physics param overrides, description)."""
    cases = {}
    t = t_grid(7200); Pw, Pc = original_losses(t)
    cases["T1_original"] = (np.stack([Pw, Pc, np.full_like(t, 20.0)], 1), [20, 20], {}, "MSL Motor as-is")
    Pw, Pc = original_losses(t, low=200, high=800, t_low=300, period=600, core=400)
    cases["T2a_duty_cycle"] = (np.stack([Pw, Pc, np.full_like(t, 20.0)], 1), [20, 20], {}, "200/800 W, 50% duty, core 400 W")
    t = t_grid(10800)
    cases["T2b_sine_load"] = (np.stack([500 + 400*np.sin(2*np.pi*t/1800), np.full_like(t, 500.0), np.full_like(t, 20.0)], 1),
                              [20, 20], {}, "smooth sinusoidal winding load")
    rng = np.random.default_rng(999); n = len(t)
    cases["T2c_random_load"] = (np.stack([aprbs(rng, n, 0, 1200), aprbs(rng, n, 100, 700), np.full_like(t, 25.0)], 1),
                                [25, 25], {}, "new random load profile")
    t = t_grid(14400); Pw, Pc = original_losses(t)
    cases["T3a_ambient_ramp"] = (np.stack([Pw, Pc, 5 + 30*t/t[-1]], 1), [5, 5], {}, "ambient ramp 5->35 degC")
    cases["T3b_ambient_sine"] = (np.stack([Pw, Pc, 20 + 10*np.sin(2*np.pi*t/3600)], 1), [20, 20], {}, "ambient 20+/-10 degC sine")
    t = t_grid(7200); Pw, Pc = original_losses(t); U1 = np.stack([Pw, Pc, np.full_like(t, 20.0)], 1)
    cases["T4a_Gc_15"] = (U1, [20, 20], {"Gc": 15.0}, "param change: cooling Gc 25->15 W/K (expected FAIL)")
    cases["T4b_Ccore_x07"] = (U1, [20, 20], {"Cc": 17500.0}, "param change: core C x0.7 (expected FAIL)")
    cases["T5_free_convection"] = (U1, [20, 20], {"free_conv": True}, "temp-dependent free convection (physics change)")
    Pw, Pc = original_losses(t, low=100, high=1500); 
    cases["T6_out_of_range"] = (np.stack([Pw, Pc, np.full_like(t, 45.0)], 1), [45, 45], {}, "1500 W bursts, 45 degC ambient (outside training)")
    return cases


if __name__ == "__main__":
    # sanity: hand estimate of steady state, and dataset generation
    U, X = training_set(0, 40); np.savez_compressed("data/train.npz", U=U, X=X)
    U, X = training_set(1, 8);  np.savez_compressed("data/val.npz", U=U, X=X)
    print("train/val", U.shape, X.shape, "T range", X.min().round(1), X.max().round(1))
    Ucase, x0, pp, _ = test_cases()["T1_original"]
    X = simulate(Ucase, x0, pp)
    print("T1 end Tw,Tc:", X[-1].round(2), " max Tw:", X[:, 0].max().round(2))
    np.savetxt("data/T1_python_reference.csv", np.column_stack([np.arange(len(X))*DT, X]),
               delimiter=",", header="time,Twinding_degC,Tcore_degC", comments="")
