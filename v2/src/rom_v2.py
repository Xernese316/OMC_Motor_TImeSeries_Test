"""v2 parametric ROM (copy of v1 src/rom.py with 7 inputs: Pw, Pc, TAmb, Gc, G, Cw, Cc).
v1 notes: Three candidates, all run free (never see true temps after t=0):
  linear : dT/dt = A z + b                        (classic linear state-space baseline)
  nss    : dT/dt = A z + b + Bq (x*u) + MLP(z)              (neural state-space / neural ODE, exportable to Modelica der())
  lstm   : seq2seq LSTM, h0 = enc(T0), T_k = dense(h_k)  (discrete black box)
z = normalized [Tw, Tc, Pw, Pc, Tamb]. Integration: RK4 with h = DT and zero-order-hold inputs.
"""
import sys, pickle, time
BUDGET = 150  # s per call
import numpy as np, jax, jax.numpy as jnp, optax
import os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))
from physics import DT

X_OFF, X_SC = 120.0, 100.0                     # T_norm = (T - 120)/100
U_OFF = jnp.array([0.0, 0.0, 20.0, 25.0, 10.0, 2500.0, 25000.0]); U_SC = jnp.array([1000.0, 1000.0, 20.0, 15.0, 3.0, 750.0, 7500.0])
IU = np.triu_indices(9)  # 45 unique quadratic features
D_SC = 0.2                                      # K/s scale of the derivative head


def nx(X): return (X - X_OFF) / X_SC
def nu(U): return (U - U_OFF) / U_SC


def init(kind, key, H=64):
    k = jax.random.split(key, 6); g = lambda kk, s: jax.random.normal(kk, s) / np.sqrt(s[-1])
    if kind in ("linear", "nss"):
        p = {"A": jnp.zeros((2, 9)), "b": jnp.zeros(2)}
        if kind == "nss":
            p |= {"Bq": jnp.zeros((2, 45)),  # full quadratic terms z_i*z_j (states, inputs, parameters): products/ratios like Pw*Tw/Cw
                  "W1": g(k[0], (H, 9)), "b1": jnp.zeros(H), "W2": g(k[1], (H, H)), "b2": jnp.zeros(H),
                  "W3": 0.01 * g(k[2], (2, H)), "b3": jnp.zeros(2)}
        return p
    H = 64
    return {"E": g(k[0], (2 * H, 2)), "eb": jnp.zeros(2 * H), "Wi": g(k[1], (4 * H, 3)), "Wh": g(k[2], (4 * H, H)),
            "bl": jnp.zeros(4 * H), "Wo": g(k[3], (2, H)), "bo": jnp.zeros(2)}


def f_ct(p, xn, un):
    """continuous-time derivative of normalized state, per second"""
    z = jnp.concatenate([xn, un]); d = p["A"] @ z + p["b"]
    if "Bq" in p: d = d + p["Bq"] @ jnp.outer(z, z)[IU]
    if "W1" in p:
        h = jnp.tanh(p["W1"] @ z + p["b1"]); h = jnp.tanh(p["W2"] @ h + p["b2"]); d = d + p["W3"] @ h + p["b3"]
    return D_SC * d / X_SC


def rollout(kind, p, x0n, Un):
    """x0n: (2,), Un: (N,3) -> (N+1,2) normalized states"""
    if kind == "lstm":
        H = p["Wo"].shape[1]; hc = jnp.tanh(p["E"] @ x0n + p["eb"])
        def step(c, u):
            h, cc = c; g = p["Wi"] @ u + p["Wh"] @ h + p["bl"]
            i, f, o, gg = jax.nn.sigmoid(g[:H]), jax.nn.sigmoid(g[H:2*H] + 1.0), jax.nn.sigmoid(g[2*H:3*H]), jnp.tanh(g[3*H:])
            cc = f * cc + i * gg; h = o * jnp.tanh(cc); return (h, cc), p["Wo"] @ h + p["bo"]
        _, Y = jax.lax.scan(step, (hc[:H], hc[H:]), Un)
        return jnp.vstack([x0n, Y])
    def step(x, u):
        k1 = f_ct(p, x, u); k2 = f_ct(p, x + DT/2*k1, u); k3 = f_ct(p, x + DT/2*k2, u); k4 = f_ct(p, x + DT*k3, u)
        x = x + DT/6*(k1 + 2*k2 + 2*k3 + k4); return x, x
    _, Y = jax.lax.scan(step, x0n, Un)
    return jnp.vstack([x0n, Y])


def predict(kind, p, U, x0):
    """physical units in/out: U (N,3), x0 (2,) degC -> (N+1,2) degC"""
    return np.asarray(rollout(kind, p, nx(jnp.asarray(x0, jnp.float32)), nu(jnp.asarray(U, jnp.float32)))) * X_SC + X_OFF


def train(kind, seed=0):
    tr, va = np.load("data/train.npz"), np.load("data/val.npz")
    Ut, Xt = nu(tr["U"]), nx(tr["X"]); Uv, Xv = nu(va["U"]), nx(va["X"])
    p = init(kind, jax.random.PRNGKey(seed))
    batched = jax.vmap(lambda p, x0, U: rollout(kind, p, x0, U), in_axes=(None, 0, 0))
    loss = lambda p, x0, U, X: jnp.mean((batched(p, x0, U)[:, 1:] - X) ** 2)
    curriculum = [(50, 1500), (200, 5000), (600, 8000)] if kind != "lstm" else [(100, 800), (400, 1200), (1500, 800)]
    total = sum(n for _, n in curriculum)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(3e-3, total, 0.03)))
    st = opt.init(p); rng = np.random.default_rng(seed); B = 64
    @jax.jit
    def upd(p, st, x0, U, X):
        l, g = jax.value_and_grad(loss)(p, x0, U, X); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st, l
    t0 = time.time(); ck = f"results/{kind}_ckpt.pkl"; start = 0
    try: p, st, rs, start = pickle.load(open(ck, "rb")); rng.bit_generator.state = rs  # resume (shell kills jobs after ~3 min)
    except FileNotFoundError: pass
    sched = [L for L, n in curriculum for _ in range(n)]
    for i in range(start, total):
        L = sched[i]
        s = rng.integers(0, len(Ut), B); o = rng.integers(0, Ut.shape[1] - L, B)
        idx = o[:, None] + np.arange(L)
        p, st, l = upd(p, st, Xt[s, o], Ut[s[:, None], idx], Xt[s[:, None], idx + 1])
        if i % 200 == 0: print(f"{kind} L={L} it={i}/{total} loss={float(l):.2e} t={time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > BUDGET:
            pickle.dump((p, st, rng.bit_generator.state, i + 1), open(ck, "wb")); print("checkpoint", i + 1, flush=True); sys.exit(3)
    # full-length free-run validation (2000 steps = 20000 s)
    vpred = batched(p, Xv[:, 0], Uv)
    err = np.abs(np.asarray(vpred - Xv)) * X_SC
    print(f"{kind} VAL free-run 20000 s: max|err| Tw={err[...,0].max():.3f} Tc={err[...,1].max():.3f} "
          f"RMSE Tw={np.sqrt((err[...,0]**2).mean()):.3f} degC  train_time={time.time()-t0:.0f}s", flush=True)
    pickle.dump(jax.tree.map(np.asarray, p), open(f"results/{kind}.pkl", "wb"))


if __name__ == "__main__":
    train(sys.argv[1])
