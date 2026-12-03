# Version 2 — parametric time-series ROM of the MSL Motor thermal example

v1 (folder above) is untouched. v2 adds the motor parameters as ROM inputs so one ROM covers a family of motors.

**Block `MotorROM_v2.MotorThermalROM`** (RealInputs/RealOutputs, drag-and-drop in OMEdit/Dymola):
- inputs: `Pw` nominal winding loss [W], `Pc` core loss [W], `TAmb` [degC]
- outputs: `Tw`, `Tc` [degC]
- parameters: `Gc` (fan fixed per run, as in the MSL example), `G`, `Cw`, `Cc`, `Tw0`, `Tc0`
- range guard: prints a warning if any input/parameter leaves the trained range or Tw > 300 degC
- version stamp: `version` constant + Documentation

**Trained envelope:** Pw 0–1200 W, Pc 0–700 W, TAmb 0–40 degC, Gc 10–40 W/K, G 7–13 W/K, Cw 1750–3250 J/K, Cc 17500–32500 J/K (±30 %, Gc 10–40).

## Package contents (`modelica/MotorROM_v2/package.mo`)
| Class | What it is |
|---|---|
| `MotorThermalROM` | the ROM block |
| `MotorPhysics` | the real MSL Motor network (HeatCapacitor, ThermalConductor, Convection...) wrapped as the same block interface |
| `Compare` | diagram: one input table -> physics block and ROM block; variables `Tw_err`, `Tc_err` |
| `Example_ROM_block` | ROM block alone, driven exactly like the original MSL example |
| `T1_original` ... `P5_motor_random_load` | 22 ready-to-run test cases (extend `Compare`) |

## Results (max winding error over the whole run, free-run, degC)
| Group | Cases | v1 | **v2** |
|---|---|---|---|
| Nominal motor, new loads/ambient | T1–T3 | 0.34–0.93 | 0.42–1.04 |
| Unseen load profiles | U1–U3 | 0.28–1.92 | 0.51–1.67 |
| Parameter changes | T4a Gc=15 / T4b Cc×0.7 | **32.6 / 4.5** | **1.8 / 1.1** |
| Unseen motors (random inside ranges) | P1–P5 | n/a | 0.37–2.54 |
| Corners of parameter box | C1–C4 | n/a | 1.2–5.2 (C1 small motor + weakest cooling, 272 degC) |
| Physics change (free convection) | T5 | 2.2 | 2.8 |
| Outside range | T6 | 12.9 | 3.1 |

Sweep of 80 random motors (original load cycle): median 1.06, 90 % below 2.5, worst 3.6 degC.
Error grows as cooling gets weaker (correlation with Gc −0.82): weak cooling = hotter = larger error (about 1–2 % of the temperature rise).

**Verdict:** v2 fixes v1's main failure (parameter changes 6–32 -> 1–2 degC) and keeps the nominal motor near 0.5 degC,
but it does not meet < 1 degC across the whole ±30 % box. Honest envelope today: ~1 degC near nominal, ≤ 2.5 degC for 90 % of
motors, up to 5 degC at the weak-cooling corners.

## How to check it on your PC
1. `python omc_validate_v2.py` (from this v2 folder). A and B must PASS (physics replica + export are correct);
   C lists ROM-vs-physics error in OMC per case and checks it matches the Python numbers above.
2. OMEdit: open `modelica/MotorROM_v2/package.mo`, open `MotorROM_v2.Compare` in **Diagram view** (table -> two blocks),
   simulate, plot `Tw_phys`, `Tw_rom`, `Tw_err`. Change `Gc`, `G`, `Cw`, `Cc` in the parameter dialog (group "Motor") and re-simulate.
3. Use the ROM in your own model: drag `MotorThermalROM` in, connect any signal sources to `Pw`, `Pc`, `TAmb`.
   Try `Gc = 50` to see the out-of-range warning.

## Reproduce
```
cd v2
python src/data_v2.py          # 400 motors (LHS + edge-biased) x 20000 s, 32 validation motors
python src/rom_v2.py nss       # re-run until it prints "VAL free-run" (checkpoints every ~150 s)
python src/evaluate_v2.py      # 22 test cases -> results/metrics.csv, plots, pred_*.csv
python src/export_v2.py        # writes modelica/MotorROM_v2
```
Model: `dT/dt = A z + b + Q (all pairwise products of z) + MLP(z)`, z = [Tw, Tc, Pw, Pc, TAmb, Gc, G, Cw, Cc] normalized, MLP 2x64 tanh.
Earlier attempts kept in `results/_ckpt/` (v2a: 240 motors, worst corner 27.7 degC; v2b: +edge data, 17.8 degC; v2c = this one).

## Next steps to reach < 1 degC everywhere (pick one)
- More data in the weak-cooling region + longer training (cheapest, ~1 h)
- Narrow the envelope (e.g. Gc ≥ 15 W/K) if real motors never go below it
- Physics-informed structure (divide the learned heat flows by Cw/Cc) — most accurate, but less generic for other models
