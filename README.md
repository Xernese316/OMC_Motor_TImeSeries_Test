# Time-Series ROM for Modelica: MSL Motor Thermal Example

A feasibility study for replacing a physics block in a Modelica system model with a **data-driven reduced-order model (ROM)**:
a small neural network, trained on simulation data, exported as **plain Modelica** (`der()` equations, `RealInput`/`RealOutput`)
so it runs natively in **OpenModelica** and **Dymola** without FMUs or external libraries.

The benchmark is the Modelica Standard Library example
[`Modelica.Thermal.HeatTransfer.Examples.Motor`](https://github.com/modelica/ModelicaStandardLibrary/blob/master/Modelica/Thermal/HeatTransfer/Examples/Motor.mo).
It is a small model on purpose: the goal is to prove a **repeatable process** (data → training → validation → Modelica export)
before applying it to heavy physics models where a ROM saves real simulation time.

---

## The physics being replaced

A 2-mass thermal model of an electric motor:

```
 winding losses ──► [winding, Cw] ──G──► [core, Cc] ──Gc──► ambient
                                             ▲
                           core losses ──────┘
```

```
Cw dTw/dt = Pw·(1 + α·(Tw − Tref)) − G·(Tw − Tc)       copper losses rise with temperature
Cc dTc/dt = Pc + G·(Tw − Tc) − Gc·(Tc − Tamb)
```

| Parameter | Value | Meaning |
|---|---|---|
| Cw / Cc | 2500 / 25000 J/K | heat capacity of winding / core |
| G | 10 W/K | winding → core conductance |
| Gc | 25 W/K | core → ambient convection (fixed fan) |
| α, Tref | 3.03e-3 1/K, 95 °C | temperature coefficient of copper losses |
| Original load | 100 W (6 min) / 1000 W (4 min) winding, 500 W core, 20 °C ambient | |

Two time constants (~250 s winding, ~1000 s core) and one mild nonlinearity (α term): simple enough to check by hand,
rich enough to show whether a ROM learns the dynamics or just memorises curves.

## ROM interface

| | Signals |
|---|---|
| Inputs | `Pw` nominal winding loss [W], `Pc` core loss [W], `TAmb` ambient [°C] |
| Outputs | `Tw` winding temperature [°C], `Tc` core temperature [°C] |
| Parameters (v2 only) | `Gc`, `G`, `Cw`, `Cc`, plus initial temperatures `Tw0`, `Tc0` |

## How the ROM predicts

The ROM learns the **rate of change** of the temperatures, not the curves themselves:

```
d[Tw, Tc]/dt = f(Tw, Tc, Pw, Pc, TAmb [, Gc, G, Cw, Cc])
f = linear part + quadratic/bilinear terms + small MLP (tanh)
```

The Modelica solver integrates `f` exactly like it integrates the physics equations. Predictions are evaluated in
**free-run**: the ROM only receives the initial temperatures and never sees the true values again, so any error would accumulate.

---

## Versions

### v1: fixed motor parameters (`/`)
Three ROM families trained on the same data and compared:

| Model | Max winding error, in-range tests | Notes |
|---|---|---|
| Linear state-space | 11–19 °C | cannot represent the α nonlinearity |
| LSTM (seq2seq) | 5–18 °C | start-up jump, drifts on slow ambient changes, fixed step size |
| **Neural state-space** | **0.34–0.93 °C** | no drift over 10 h, exported to Modelica |

Trained range: Pw 0–1200 W, Pc 0–700 W, TAmb 0–40 °C, nominal parameters.
Fails, as designed, when motor parameters change (cooling Gc 25 → 15: 32.6 °C error). That motivated v2.

### v2: parametric ROM (`/v2`)
Motor parameters become ROM inputs, so one ROM covers a family of motors
(Gc 10–40 W/K, G 7–13 W/K, Cw 1750–3250 J/K, Cc 17500–32500 J/K, i.e. ±30 %; Gc fixed per run like the original fan).

| Test group | v1 | v2 |
|---|---|---|
| Original motor, new loads / ambient profiles | 0.34–0.93 | 0.42–1.04 |
| Parameter change: Gc = 15 / core C × 0.7 | **32.6 / 4.5** | **1.8 / 1.1** |
| Unseen motors inside the ranges | n/a | 0.37–2.54 |
| Corners of the parameter box | n/a | 1.2–5.2 |
| 80 random motors | n/a | median 1.06, 90 % < 2.5, worst 3.6 |

Error grows as cooling weakens (hotter motor). v2 ships as Modelica blocks with icons, a diagram-view comparison model,
an out-of-range warning and a version stamp. Details: [`v2/README.md`](v2/README.md).

### Test matrix (both versions)
| Case | What changes |
|---|---|
| T1 | original MSL example |
| T2a/b/c | new duty cycle, sinusoidal load, random load |
| T3a/b | ambient ramp 5→35 °C, ambient sine 20±10 °C |
| T4a/b | Gc 25→15 W/K, core C × 0.7 |
| T5 | temperature-dependent free convection (physics change, never trained) |
| T6 | 1500 W bursts, 45 °C ambient (outside training range) |
| U1–U3 | unseen profiles: steady load, staircase + hot shutdown, fast pulses |
| P1–P5, C1–C4 (v2) | unseen motors and parameter-space corners |

---

## Repository layout

```
.
├── README.md                    this file
├── omc_validate.py              v1 validation inside OpenModelica
├── src/                         v1 pipeline
│   ├── physics.py               exact Python replica of the MSL Motor + test cases
│   ├── rom.py                   linear / neural state-space / LSTM models + training (JAX)
│   ├── evaluate.py              free-run evaluation, metrics, plots
│   └── export_modelica.py       writes the Modelica package
├── data/                        v1 training/validation data (.npz) + MSL reference curve
├── modelica/MotorROM/           v1 Modelica package (ROM, physics wrapper, Compare, test models)
├── results/                     v1 trained models, metrics.csv, summary_table.md, plots/
└── v2/
    ├── README.md
    ├── omc_validate_v2.py
    ├── src/                     data_v2.py, rom_v2.py, evaluate_v2.py, export_v2.py
    ├── data/
    ├── modelica/MotorROM_v2/    MotorThermalROM block, MotorPhysics block, Compare, Example_ROM_block, 22 test models
    └── results/                 nss.pkl, metrics.csv, plots/, random_motor_sweep.npz
```

## Quick start

### Use the ROM in OpenModelica / Dymola
1. Open `v2/modelica/MotorROM_v2/package.mo` (MSL 4.x required).
2. Simulate `MotorROM_v2.Compare` and plot `Tw_phys`, `Tw_rom`, `Tw_err`.
3. Change `Gc`, `G`, `Cw`, `Cc` in the parameter dialog (group "Motor") and re-simulate.
4. In your own model, drag in `MotorThermalROM` and connect signal sources to `Pw`, `Pc`, `TAmb`.

### Validate inside OpenModelica
```
pip install OMPython numpy
python omc_validate.py            # v1
cd v2 && python omc_validate_v2.py
```
| Check | What it proves | Pass |
|---|---|---|
| A | Python physics used for training == MSL Motor in OMC | < 0.05 °C |
| B | exported Modelica ROM == trained Python ROM | < 0.05 °C |
| C | ROM vs physics, both in OMC | v1: < 1 °C for T1–T3; v2: matches the reported numbers |

### Reproduce training (Python 3.10+)
```
pip install numpy scipy matplotlib jax optax
# v1
python src/physics.py
python src/rom.py nss              # also: linear, lstm. Re-run until it prints "VAL free-run" (checkpoints ~150 s)
python src/evaluate.py
python src/export_modelica.py
# v2
cd v2
python src/data_v2.py
python src/rom_v2.py nss
python src/evaluate_v2.py
python src/export_v2.py
```
Training data comes from the Python replica of the MSL equations (RK4, 0.5 s substeps), driven by random
step inputs (APRBS). v2 samples motors with a Latin hypercube plus edge-biased draws, and adds heat-up/shutdown sequences.

---

## Limitations
- **No speed-up on this example.** The Motor model is already 2 ODEs; this repo validates the process, not the payoff.
- **Envelope-bound.** The ROM always returns a value; outside the trained ranges it extrapolates (v1 T6: 12.9 °C error).
  v2 prints a warning when inputs or parameters leave the range.
- **v2 is not < 1 °C everywhere.** About 0.5 °C near the nominal motor, up to 5 °C at the weak-cooling corners.
- **Simulation data only.** No measured motor data has been used.
- **Dymola not yet tested.** The code is standard Modelica 3.x with MSL 4.0.
- **LSTM not exported.** It lost on accuracy and is awkward in Modelica (fixed step).

## Roadmap
- [ ] Reach < 1 °C across the v2 envelope (more weak-cooling data, or physics-informed structure)
- [ ] Dymola test
- [ ] Apply the process to a heavy physics model and measure the speed-up
- [ ] Package the pipeline as a reusable tool / skill for arbitrary Modelica models

## Tech stack
Modelica (MSL 4.x) · OpenModelica / OMPython · Python · JAX + Optax · NumPy / SciPy · Matplotlib
