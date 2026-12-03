"""Run on YOUR Windows machine (OpenModelica + OMPython):   python omc_validate.py
Three checks, all inside OpenModelica:
  A  physics replica : MSL Motor / MotorPhysics in OMC  == Python physics used for training   (< 0.05 degC)
  B  export          : NSS_ROM in OMC                    == trained Python ROM                 (< 0.05 degC)
  C  ROM accuracy    : NSS_ROM in OMC vs physics in OMC  (target < 1 degC winding for T1-T3; T4-T6 are expected to fail)
"""
import csv, pathlib, numpy as np
from OMPython import OMCSessionZMQ

HERE = pathlib.Path(__file__).resolve().parent
EXPECT_FAIL = ("T4", "T5", "T6")


def read(path, *cols):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["time"]) for r in rows])
    t, keep = np.unique(t[::-1], return_index=True); keep = len(rows) - 1 - keep  # drop duplicate event points (keep last)
    return t, [np.array([float(rows[i][c]) for i in keep]) for c in cols]


def sim(omc, expr):
    r = omc.sendExpression(expr)
    if not r or not r.get("resultFile"):
        raise RuntimeError(f"{expr}\n{r}\n{omc.sendExpression('getErrorString()')}")
    return r["resultFile"]


omc = OMCSessionZMQ()
work = HERE / "omc_work"; work.mkdir(exist_ok=True)
omc.sendExpression(f'cd("{work.as_posix()}")')
assert omc.sendExpression("loadModel(Modelica)"), omc.sendExpression("getErrorString()")
assert omc.sendExpression(f'loadFile("{(HERE / "modelica/MotorROM/package.mo").as_posix()}")'), omc.sendExpression("getErrorString()")

out = ["check,case,max_err_Tw,max_err_Tc,limit,verdict"]
def log(chk, case, ew, ec, lim, expect_fail=False):
    ok = max(ew, ec) < lim if chk != "C" else ew < lim
    v = "PASS" if ok else ("FAIL (expected)" if expect_fail else "FAIL")
    out.append(f"{chk},{case},{ew:.3f},{ec:.3f},{lim},{v}"); print(f"{chk}  {case:20s} Tw {ew:7.3f}  Tc {ec:7.3f}  -> {v}")

# A0: the untouched MSL example vs the Python replica
f = sim(omc, 'simulate(Modelica.Thermal.HeatTransfer.Examples.Motor, stopTime=7200, numberOfIntervals=720, tolerance=1e-8, outputFormat="csv")')
t, (tw, tc) = read(f, "Twinding.T", "Tcore.T")
tr, (twr, tcr) = read(HERE / "data/T1_python_reference.csv", "Twinding_degC", "Tcore_degC")
log("A", "MSL_Motor_example", abs(np.interp(tr, t, tw) - twr).max(), abs(np.interp(tr, t, tc) - tcr).max(), 0.05)

for res in sorted((HERE / "results").glob("pred_*_nss.csv")):
    case = res.name[5:-8]
    f = sim(omc, f'simulate(MotorROM.{case}, outputFormat="csv")')
    t, (twp, twr_, tcp, tcr_) = read(f, "Tw_phys", "Tw_rom", "Tc_phys", "Tc_rom")
    tp, (pyTwp, pyTcp, pyTwr, pyTcr) = read(res, "Tw_phys", "Tc_phys", "Tw_rom", "Tc_rom")
    I = lambda y: np.interp(tp, t, y)
    log("A", case, abs(I(twp) - pyTwp).max(), abs(I(tcp) - pyTcp).max(), 0.05)
    log("B", case, abs(I(twr_) - pyTwr).max(), abs(I(tcr_) - pyTcr).max(), 0.05)
    log("C", case, abs(twr_ - twp).max(), abs(tcr_ - tcp).max(), 1.0, case.startswith(EXPECT_FAIL))

(HERE / "results/omc_validation.csv").write_text("\n".join(out) + "\n")
bad = [l for l in out[1:] if l.endswith(",FAIL")]
print("\nALL CHECKS AS EXPECTED" if not bad else f"\n{len(bad)} UNEXPECTED FAILURE(S):\n" + "\n".join(bad))
