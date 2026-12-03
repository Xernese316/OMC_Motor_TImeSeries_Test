"""Free-run the v2 ROM on all v1 tests + unseen profiles + unseen motors + parameter-space corners."""
import sys, os, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../src"))
from physics import simulate, test_cases, original_losses, t_grid, DT, NOMINAL
from rom_v2 import predict
from data_v2 import PNAMES

P = pickle.load(open("results/nss.pkl", "rb")) if os.path.exists("results/nss.pkl") else None


def steps(rows, T=7200.0):
    t = t_grid(T); U = np.zeros((len(t), 3))
    for r in rows: U[t >= r[0]] = r[1:]
    return U


def cases():
    c = {k: (U, x0, pp, d.replace("expected FAIL", "v1 failed")) for k, (U, x0, pp, d) in test_cases().items()}
    c["U1_steady"] = (steps([(0, 450, 350, 15)]), [15, 15], {}, "unseen: constant load")
    c["U2_staircase"] = (steps([(0, 200, 300, 30), (1200, 500, 300, 30), (2400, 800, 300, 30), (3600, 1100, 300, 30), (4800, 0, 300, 10)]),
                         [30, 30], {}, "unseen: staircase then hot shutdown (v1: 1.9 degC)")
    c["U3_pulses"] = (steps([(0, 0, 600, 5)] + [(600*i + 300*j, 1000 if j == 0 else 50, 600, 5) for i in range(1, 12) for j in (0, 1)]),
                      [5, 5], {}, "unseen: fast pulses, cold start")
    U1 = c["T1_original"][0]; rng = np.random.default_rng(123)
    for i in range(4):  # unseen motors (random, inside ranges)
        pp = dict(Gc=rng.uniform(10, 40), G=rng.uniform(7, 13), Cw=rng.uniform(1750, 3250), Cc=rng.uniform(17500, 32500))
        c[f"P{i+1}_unseen_motor"] = (U1, [20, 20], pp, "unseen motor: " + ", ".join(f"{k}={v:.4g}" for k, v in pp.items()))
    corners = {"C1_small_weakcooling": (10, 7, 1750, 17500), "C2_big_strongcooling": (40, 13, 3250, 32500),
               "C3_big_weakcooling": (10, 13, 3250, 32500), "C4_small_strongcooling": (40, 7, 1750, 17500)}
    for n, v in corners.items():
        c[n] = (U1, [20, 20], dict(zip(PNAMES, map(float, v))), "corner: " + ", ".join(f"{k}={x:g}" for k, x in zip(PNAMES, v)))
    rng = np.random.default_rng(7); t = t_grid(10800)
    from physics import aprbs
    pp = dict(Gc=17.0, G=8.5, Cw=3000.0, Cc=20000.0)
    c["P5_motor_random_load"] = (np.stack([aprbs(rng, len(t), 0, 1000), aprbs(rng, len(t), 100, 600), aprbs(rng, len(t), 5, 35, hold=(30, 300))], 1),
                                 [30, 30], pp, "unseen motor + random load + random ambient")
    return c


def rom_inputs(U, pp):
    p = [pp.get(k, NOMINAL[k]) for k in PNAMES]
    return np.column_stack([U, np.tile(p, (len(U), 1))])


if __name__ == "__main__":
    rows = ["case,maxerr_Tw,rmse_Tw,maxerr_Tc,rmse_Tc,peak_Tw_phys,description"]
    for name, (U, x0, pp, desc) in cases().items():
        X = simulate(U, x0, pp); Y = predict("nss", P, rom_inputs(U, pp), x0); e = Y - X
        rows.append(f"{name},{abs(e[:,0]).max():.3f},{np.sqrt((e[:,0]**2).mean()):.3f},{abs(e[:,1]).max():.3f},"
                    f"{np.sqrt((e[:,1]**2).mean()):.3f},{X[:,0].max():.1f},\"{desc}\"")
        np.savetxt(f"results/pred_{name}.csv", np.column_stack([np.arange(len(X))*DT, X, Y]), delimiter=",",
                   header="time,Tw_phys,Tc_phys,Tw_rom,Tc_rom", comments="")
        t = np.arange(len(X)) * DT / 60; fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        for i, lab in enumerate(["Twinding [degC]", "Tcore [degC]"]):
            ax[i].plot(t, X[:, i], "k", lw=2.5, label="physics"); ax[i].plot(t, Y[:, i], "--", c="tab:orange", label="ROM v2"); ax[i].set_ylabel(lab)
        ax[0].set_title(f"{name}: {desc}  (max Tw err {abs(e[:,0]).max():.2f} degC)", fontsize=9); ax[0].legend(); ax[1].set_xlabel("time [min]")
        fig.tight_layout(); fig.savefig(f"results/plots/{name}.png", dpi=90); plt.close(fig)
    open("results/metrics.csv", "w").write("\n".join(rows) + "\n"); print("\n".join(r.rsplit(",", 1)[0] for r in rows))
