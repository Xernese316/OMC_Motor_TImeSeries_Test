"""Write modelica/MotorROM: the neural state-space ROM as plain Modelica der() equations,
the physics wrapper (real MSL components), a Compare model and one ready-to-run model per test case."""
import os, pickle, numpy as np
from physics import test_cases, DT, simulate
from rom import X_OFF, X_SC, D_SC, U_OFF, U_SC, predict

OUT = "modelica/MotorROM"; os.makedirs(f"{OUT}/Resources", exist_ok=True)
p = {k: np.asarray(v, float) for k, v in pickle.load(open("results/nss.pkl", "rb")).items()}
H = p["W1"].shape[0]


def arr(a):
    if a.ndim == 1: return "{" + ", ".join(f"{v:.17g}" for v in a) + "}"
    return "{" + ",\n      ".join(arr(r) for r in a) + "}"


# exact numpy mirror of the Modelica equations below (used to check the export)
def f_np(xn, un):
    z = np.concatenate([xn, un]); q = np.outer(xn, un).ravel()
    h1 = np.tanh(p["W1"] @ z + p["b1"]); h2 = np.tanh(p["W2"] @ h1 + p["b2"])
    return D_SC / X_SC * (p["A"] @ z + p["b"] + p["Bq"] @ q + p["W3"] @ h2 + p["b3"])


rom = f'''model NSS_ROM "Neural state-space ROM of the MSL Motor thermal network (inputs: losses W, ambient degC)"
  parameter Real Tw0 = 20 "Initial winding temperature [degC]";
  parameter Real Tc0 = 20 "Initial core temperature [degC]";
  Modelica.Blocks.Interfaces.RealInput Pw(unit="W") "Nominal winding losses (before temperature correction)";
  Modelica.Blocks.Interfaces.RealInput Pc(unit="W") "Core losses";
  Modelica.Blocks.Interfaces.RealInput TAmb "Ambient temperature [degC]";
  Modelica.Blocks.Interfaces.RealOutput Tw "Winding temperature [degC]";
  Modelica.Blocks.Interfaces.RealOutput Tc "Core temperature [degC]";
protected
  constant Integer H = {H};
  parameter Real A[2, 5] = {arr(p["A"])};
  parameter Real b[2] = {arr(p["b"])};
  parameter Real Bq[2, 6] = {arr(p["Bq"])};
  parameter Real W1[H, 5] = {arr(p["W1"])};
  parameter Real b1[H] = {arr(p["b1"])};
  parameter Real W2[H, H] = {arr(p["W2"])};
  parameter Real b2[H] = {arr(p["b2"])};
  parameter Real W3[2, H] = {arr(p["W3"])};
  parameter Real b3[2] = {arr(p["b3"])};
  Real xn[2](start = {{(Tw0 - {X_OFF}) / {X_SC}, (Tc0 - {X_OFF}) / {X_SC}}}, each fixed = true) "normalized state";
  Real un[3] "normalized inputs";
  Real z[5]; Real q[6]; Real a1[H]; Real h1[H]; Real a2[H]; Real h2[H];
equation
  un = {{(Pw - {U_OFF[0]}) / {U_SC[0]}, (Pc - {U_OFF[1]}) / {U_SC[1]}, (TAmb - {U_OFF[2]}) / {U_SC[2]}}};
  z = cat(1, xn, un);
  q = {{xn[1]*un[1], xn[1]*un[2], xn[1]*un[3], xn[2]*un[1], xn[2]*un[2], xn[2]*un[3]}};
  a1 = W1*z + b1;  h1 = {{tanh(a1[i]) for i in 1:H}};
  a2 = W2*h1 + b2; h2 = {{tanh(a2[i]) for i in 1:H}};
  der(xn) = {D_SC / X_SC}*(A*z + b + Bq*q + W3*h2 + b3);
  Tw = xn[1]*{X_SC} + {X_OFF};
  Tc = xn[2]*{X_SC} + {X_OFF};
end NSS_ROM;'''

physics = '''model MotorPhysics "Thermal network of Modelica.Thermal.HeatTransfer.Examples.Motor with external inputs"
  parameter Real Cw = 2500 "Winding heat capacity [J/K]";
  parameter Real Cc = 25000 "Core heat capacity [J/K]";
  parameter Real G = 10 "Winding-core conductance [W/K]";
  parameter Real Gc = 25 "Convective conductance [W/K] (value at dT=40 K if freeConvection)";
  parameter Boolean freeConvection = false "true: Gc = Gc*(|Tcore-TAmb|/40)^0.25";
  parameter Real Tw0 = 20 "Initial winding temperature [degC]";
  parameter Real Tc0 = 20 "Initial core temperature [degC]";
  Modelica.Blocks.Interfaces.RealInput Pw(unit="W");
  Modelica.Blocks.Interfaces.RealInput Pc(unit="W");
  Modelica.Blocks.Interfaces.RealInput TAmb "[degC]";
  Modelica.Blocks.Interfaces.RealOutput Tw "[degC]";
  Modelica.Blocks.Interfaces.RealOutput Tc "[degC]";
  Modelica.Thermal.HeatTransfer.Sources.PrescribedHeatFlow windingLosses(T_ref = 368.15, alpha = 3.03E-3);
  Modelica.Thermal.HeatTransfer.Components.HeatCapacitor winding(C = Cw, T(start = Modelica.Units.Conversions.from_degC(Tw0), fixed = true));
  Modelica.Thermal.HeatTransfer.Components.ThermalConductor winding2core(G = G);
  Modelica.Thermal.HeatTransfer.Sources.PrescribedHeatFlow coreLosses;
  Modelica.Thermal.HeatTransfer.Components.HeatCapacitor core(C = Cc, T(start = Modelica.Units.Conversions.from_degC(Tc0), fixed = true));
  Modelica.Thermal.HeatTransfer.Components.Convection convection;
  Modelica.Thermal.HeatTransfer.Celsius.PrescribedTemperature environment;
  Modelica.Blocks.Sources.RealExpression gc(y = if freeConvection then Gc*(max(abs(core.T - environment.port.T), 0.1)/40)^0.25 else Gc);
equation
  connect(Pw, windingLosses.Q_flow);
  connect(windingLosses.port, winding.port);
  connect(winding.port, winding2core.port_a);
  connect(winding2core.port_b, core.port);
  connect(Pc, coreLosses.Q_flow);
  connect(coreLosses.port, core.port);
  connect(core.port, convection.solid);
  connect(convection.fluid, environment.port);
  connect(TAmb, environment.T);
  connect(gc.y, convection.Gc);
  Tw = Modelica.Units.Conversions.to_degC(winding.T);
  Tc = Modelica.Units.Conversions.to_degC(core.T);
end MotorPhysics;'''

compare = '''model Compare "Physics vs ROM fed with identical inputs from a table file; change parameters here to run your own tests"
  parameter String fileName = Modelica.Utilities.Files.loadResource("modelica://MotorROM/Resources/inputs_T1_original.txt") "Input table tab(:,4) = [time, Pw W, Pc W, TAmb degC]";
  parameter Real Tw0 = 20 "[degC]";
  parameter Real Tc0 = 20 "[degC]";
  parameter Real Gc = 25 "Physics only: convective conductance [W/K]";
  parameter Real Cc = 25000 "Physics only: core heat capacity [J/K]";
  parameter Boolean freeConvection = false "Physics only";
  Modelica.Blocks.Sources.CombiTimeTable inputs(tableOnFile = true, tableName = "tab", fileName = fileName, columns = 2:4,
    smoothness = Modelica.Blocks.Types.Smoothness.ConstantSegments, extrapolation = Modelica.Blocks.Types.Extrapolation.HoldLastPoint);
  MotorPhysics physics(Tw0 = Tw0, Tc0 = Tc0, Gc = Gc, Cc = Cc, freeConvection = freeConvection);
  NSS_ROM rom(Tw0 = Tw0, Tc0 = Tc0);
  Real Tw_phys = physics.Tw;
  Real Tw_rom = rom.Tw;
  Real Tc_phys = physics.Tc;
  Real Tc_rom = rom.Tc;
  Real Tw_err = rom.Tw - physics.Tw "ROM error, winding [K]";
  Real Tc_err = rom.Tc - physics.Tc "ROM error, core [K]";
equation
  connect(inputs.y[1], physics.Pw); connect(inputs.y[2], physics.Pc); connect(inputs.y[3], physics.TAmb);
  connect(inputs.y[1], rom.Pw);     connect(inputs.y[2], rom.Pc);     connect(inputs.y[3], rom.TAmb);
end Compare;'''

PARAM = {"Gc": "Gc", "Cc": "Cc", "free_conv": "freeConvection"}
cases_mo, n_chk = [], []
for name, (U, x0, pp, desc) in test_cases().items():
    t = np.arange(len(U)) * DT
    tab = np.column_stack([t, U])
    with open(f"{OUT}/Resources/inputs_{name}.txt", "w") as fh:
        fh.write(f"#1\ndouble tab({len(tab)},4)\n"); np.savetxt(fh, tab, fmt="%.10g")
    mods = [f'fileName = Modelica.Utilities.Files.loadResource("modelica://MotorROM/Resources/inputs_{name}.txt")',
            f"Tw0 = {x0[0]}", f"Tc0 = {x0[1]}"] + [f"{PARAM[k]} = {str(v).lower()}" for k, v in pp.items()]
    cases_mo.append(f'model {name} "{desc}"\n  extends Compare({", ".join(mods)});\n'
                    f'  annotation(experiment(StopTime = {len(U)*DT:g}, Interval = {DT:g}, Tolerance = 1e-8));\nend {name};')
    # export check: continuous-time ROM (fine RK4, what OMC/Dymola solve) vs trained discrete RK4(h=10 s) ROM
    xn = (np.array(x0, float) - X_OFF) / X_SC; Y = [xn.copy()]; h = DT / 20
    for u in (U - np.asarray(U_OFF)) / np.asarray(U_SC):
        for _ in range(20):
            k1 = f_np(xn, u); k2 = f_np(xn + h/2*k1, u); k3 = f_np(xn + h/2*k2, u); k4 = f_np(xn + h*k3, u)
            xn = xn + h/6*(k1 + 2*k2 + 2*k3 + k4)
        Y.append(xn.copy())
    Yc = np.array(Y) * X_SC + X_OFF
    n_chk.append((name, np.abs(Yc - predict("nss", pickle.load(open("results/nss.pkl", "rb")), U, x0)).max(),
                  np.abs(Yc - simulate(U, x0, pp)).max(axis=0)))

pkg = "package MotorROM \"Time-series ROM experiment on Modelica.Thermal.HeatTransfer.Examples.Motor (MSL 4.x)\"\n" \
      + "\n\n".join([rom, physics, compare] + cases_mo) \
      + '\n  annotation(uses(Modelica(version="4.0.0")));\nend MotorROM;\n'
open(f"{OUT}/package.mo", "w").write(pkg)
print("export check  (continuous ROM vs trained ROM | continuous ROM vs physics Tw,Tc) [degC]")
for n, d, e in n_chk: print(f"  {n:20s} {d:.4f} | {e[0]:.3f} {e[1]:.3f}")
