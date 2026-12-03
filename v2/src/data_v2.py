"""v2 dataset: every sequence is a different motor (Gc, G, Cw, Cc from a Latin hypercube) with random loads.
Reuses the v1 physics replica (../../src/physics.py) for test cases; training data uses a batched copy of the same equations.
ROM input vector per step: [Pw, Pc, TAmb, Gc, G, Cw, Cc]  (last 4 constant within a run, fan speed fixed as in the MSL example)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))
import numpy as np
from physics import DT, NOMINAL, RANGES, aprbs

PRANGES = dict(Gc=(10.0, 40.0), G=(7.0, 13.0), Cw=(1750.0, 3250.0), Cc=(17500.0, 32500.0))
PNAMES = list(PRANGES)
TMAX = 300.0  # degC, ROM warns above this
TCAP = 330.0  # degC, training data goes a bit beyond TMAX so accuracy holds up to the warning limit


def simulate_batch(U, x0, sub=20):
    """U: (B,N,7) as above, x0: (B,2) -> X (B,N+1,2). Same equations/RK4 as physics.simulate (free_conv=False)."""
    a, Tr = NOMINAL["alpha"], NOMINAL["Tref"]
    B, N, _ = U.shape; X = np.empty((B, N + 1, 2)); X[:, 0] = x0; x = np.array(x0, float); h = DT / sub
    def f(x, u):
        Tw, Tc = x[:, 0], x[:, 1]; Pw, Pc, Ta, Gc, G, Cw, Cc = u.T; q = G * (Tw - Tc)
        return np.stack([(Pw * (1 + a * (Tw - Tr)) - q) / Cw, (Pc + q - Gc * (Tc - Ta)) / Cc], 1)
    for k in range(N):
        u = U[:, k]
        for _ in range(sub):
            k1 = f(x, u); k2 = f(x + h/2*k1, u); k3 = f(x + h/2*k2, u); k4 = f(x + h*k3, u)
            x = x + h/6*(k1 + 2*k2 + 2*k3 + k4)
        X[:, k + 1] = x
    return X


def lhs(rng, n):
    """Half Latin hypercube (uniform), half edge-biased arcsine draws so corners of the parameter space are covered -> (n,4)"""
    m = n // 2
    P = (rng.permuted(np.tile(np.arange(m), (4, 1)), axis=1).T + rng.uniform(size=(m, 4))) / m
    P = np.vstack([P, rng.beta(0.3, 0.3, size=(n - m, 4))])
    lo, hi = np.array([PRANGES[k] for k in PNAMES]).T
    return lo + P * (hi - lo)


def dataset(seed, n_seq, T_end=20000.0, shutdown_frac=0.3):
    rng = np.random.default_rng(seed); n = int(T_end / DT); P = lhs(rng, n_seq); U = np.empty((n_seq, n, 7))
    for i in range(n_seq):
        if rng.uniform() < shutdown_frac:  # long hot/cold blocks: heat-up then shutdown, with ambient jumps (v1 weak spot U2)
            hot = rng.uniform() < 0.5; Pw = np.empty(n); j = 0
            while j < n:
                L = rng.integers(100, 400); Pw[j:j+L] = rng.uniform(900, 1200) if hot else rng.uniform(0, 150); hot = not hot; j += L
        else:
            Pw = aprbs(rng, n, *RANGES["Pw"])
        U[i, :, 0] = Pw; U[i, :, 1] = aprbs(rng, n, *RANGES["Pc"]); U[i, :, 2] = aprbs(rng, n, *RANGES["Tamb"], hold=(30, 500))
        U[i, :, 3:] = P[i]
    x0 = rng.uniform(0, 120, (n_seq, 2)); X = simulate_batch(U, x0)
    for _ in range(10):  # keep it physical: weak cooling + full load can exceed any insulation class -> scale those runs' losses down
        bad = X[..., 0].max(1) > TCAP
        if not bad.any(): break
        U[bad, :, :2] *= 0.8; X[bad] = simulate_batch(U[bad], x0[bad])
    return U, X


if __name__ == "__main__":
    for name, seed, n in [("train", 10, 400), ("val", 11, 32)]:
        U, X = dataset(seed, n); np.savez_compressed(f"data/{name}.npz", U=U, X=X)
        print(name, U.shape, "Tw pct 50/99/max", np.percentile(X[..., 0], [50, 99, 100]).round(1),
              "Tc max", X[..., 1].max().round(1))
