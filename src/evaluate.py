"""Free-run every ROM on every held-out test case vs the physics model; write metrics + plots."""
import sys, pickle, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from physics import simulate, test_cases, DT
from rom import predict

KINDS = sys.argv[1:] or ["linear", "nss", "lstm"]
P = {k: pickle.load(open(f"results/{k}.pkl", "rb")) for k in KINDS}
rows = ["case,model,maxerr_Tw,rmse_Tw,maxerr_Tc,rmse_Tc,peak_Tw_err,final_Tw_err"]
for name, (U, x0, pp, desc) in test_cases().items():
    X = simulate(U, x0, pp); t = np.arange(len(X)) * DT / 60
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for i, lab in enumerate(["Twinding", "Tcore"]): ax[i].plot(t, X[:, i], "k", lw=2.5, label="physics (MSL Motor)")
    for k in KINDS:
        Y = predict(k, P[k], U, x0); e = Y - X
        rows.append(f"{name},{k},{abs(e[:,0]).max():.3f},{np.sqrt((e[:,0]**2).mean()):.3f},{abs(e[:,1]).max():.3f},"
                    f"{np.sqrt((e[:,1]**2).mean()):.3f},{Y[:,0].max()-X[:,0].max():.3f},{e[-1,0]:.3f}")
        for i in range(2): ax[i].plot(t, Y[:, i], "--", label=k)
        np.savetxt(f"results/pred_{name}_{k}.csv", np.column_stack([np.arange(len(X))*DT, X, Y]), delimiter=",",
                   header="time,Tw_phys,Tc_phys,Tw_rom,Tc_rom", comments="")
    ax[0].set_ylabel("Twinding [degC]"); ax[1].set_ylabel("Tcore [degC]"); ax[1].set_xlabel("time [min]")
    ax[0].set_title(f"{name}: {desc}"); ax[0].legend(fontsize=8); fig.tight_layout()
    fig.savefig(f"results/plots/{name}.png", dpi=90); plt.close(fig)
open("results/metrics.csv", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
