"""Run on YOUR Windows machine (OpenModelica + OMPython), from the v2 folder:   python omc_validate_v2.py
  A  physics replica : MSL Motor + MotorPhysics in OMC == Python physics used for training    (must be < 0.05 degC)
  B  export          : MotorThermalROM in OMC          == trained Python ROM                  (must be < 0.05 degC)
  C  ROM accuracy    : ROM vs physics in OMC, reported per case next to the Python result (should agree within 0.1 degC)
"""
import csv, pathlib, numpy as np
from OMPython import OMCSessionZMQ

HERE = pathlib.Path(__file__).resolve().parent


def read(path, *cols):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["time"]) for r in rows])
    t, keep = np.unique(t[::-1], return_index=True); keep = len(rows) - 1 - keep  # drop duplicate event points
    return t, [np.array([float(rows[i][c]) for i in keep]) for c in cols]


def sim(omc, expr):
    r = omc.sendExpression(expr)
    if not r or not r.get("resultFile"):
        raise RuntimeError(f"{expr}\n{r}\n{omc.sendExpression('getErrorString()')}")
    return r["resultFile"]


py = {r["case"]: float(r["maxerr_Tw"]) for r in csv.DictReader(open(HERE / "results/metrics.csv"))}
omc = OMCSessionZMQ(); work = HERE / "omc_work"; work.mkdir(exist_ok=True)
omc.sendExpression(f'cd("{work.as_posix()}")')
assert omc.sendExpression("loadModel(Modelica)"), omc.sendExpression("getErrorString()")
assert omc.sendExpression(f'loadFile("{(HERE / "modelica/MotorROM_v2/package.mo").as_posix()}")'), omc.sendExpression("getErrorString()")

out, bad = ["check,case,err_Tw,err_Tc,python_Tw,verdict"], []
def log(chk, case, ew, ec, ref=float("nan")):
    if chk in "AB": v = "PASS" if max(ew, ec) < 0.05 else "FAIL"
    else: v = ("<1 degC" if ew < 1 else ">=1 degC") + (" | matches Python" if abs(ew - ref) < 0.1 else " | DIFFERS from Python")
    if "FAIL" in v or "DIFFERS" in v: bad.append(f"{chk} {case}")
    out.append(f"{chk},{case},{ew:.3f},{ec:.3f},{ref:.3f},{v}"); print(f"{chk}  {case:24s} Tw {ew:7.3f}  Tc {ec:7.3f}  {v}")

f = sim(omc, 'simulate(Modelica.Thermal.HeatTransfer.Examples.Motor, stopTime=7200, numberOfIntervals=720, tolerance=1e-8, outputFormat="csv")')
t, (tw, tc) = read(f, "Twinding.T", "Tcore.T")
tr, (twr, tcr) = read(HERE / "../data/T1_python_reference.csv", "Twinding_degC", "Tcore_degC")
log("A", "MSL_Motor_example", abs(np.interp(tr, t, tw) - twr).max(), abs(np.interp(tr, t, tc) - tcr).max())
f = sim(omc, 'simulate(MotorROM_v2.Example_ROM_block, outputFormat="csv")'); print("   Example_ROM_block simulates OK")

for case in py:
    f = sim(omc, f'simulate(MotorROM_v2.{case}, outputFormat="csv")')
    t, (twp, twr_, tcp, tcr_) = read(f, "Tw_phys", "Tw_rom", "Tc_phys", "Tc_rom")
    tp, (pTwp, pTcp, pTwr, pTcr) = read(HERE / f"results/pred_{case}.csv", "Tw_phys", "Tc_phys", "Tw_rom", "Tc_rom")
    I = lambda y: np.interp(tp, t, y)
    log("A", case, abs(I(twp) - pTwp).max(), abs(I(tcp) - pTcp).max())
    log("B", case, abs(I(twr_) - pTwr).max(), abs(I(tcr_) - pTcr).max())
    log("C", case, abs(twr_ - twp).max(), abs(tcr_ - tcp).max(), py[case])

(HERE / "results/omc_validation.csv").write_text("\n".join(out) + "\n")
print("\nALL CHECKS AS EXPECTED" if not bad else f"\n{len(bad)} PROBLEM(S): " + ", ".join(bad))
