"""Write v2/modelica/MotorROM_v2: graphical blocks (RealInput/RealOutput) for ROM and physics, Compare diagram,
ROM-only example, one model per test case, range guard and version stamp."""
import os, sys, pickle, datetime, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from rom_v2 import X_OFF, X_SC, D_SC, U_OFF, U_SC, IU, predict
from data_v2 import PRANGES, PNAMES, TMAX
from evaluate_v2 import cases, rom_inputs
from physics import DT, RANGES, NOMINAL, simulate

OUT = "modelica/MotorROM_v2"; os.makedirs(f"{OUT}/Resources", exist_ok=True)
p = {k: np.asarray(v, float) for k, v in pickle.load(open("results/nss.pkl", "rb")).items()}
H = p["W1"].shape[0]; uo, us = np.asarray(U_OFF), np.asarray(U_SC)
VERSION = f"MotorThermalROM v2 | neural state-space, H={H} | quadratic+MLP | 400 motors (LHS + edge-biased) x 20000 s | MSL 4.x Motor equations | {datetime.date.today()}"


def arr(a):
    return "{" + ", ".join(f"{v:.17g}" for v in a) + "}" if a.ndim == 1 else "{" + ",\n      ".join(arr(r) for r in a) + "}"


def f_np(xn, un):  # mirror of the Modelica equations, for the export check
    z = np.concatenate([xn, un]); q = np.outer(z, z)[IU]
    h1 = np.tanh(p["W1"] @ z + p["b1"]); h2 = np.tanh(p["W2"] @ h1 + p["b2"])
    return D_SC / X_SC * (p["A"] @ z + p["b"] + p["Bq"] @ q + p["W3"] @ h2 + p["b3"])


IN = '''  Modelica.Blocks.Interfaces.RealInput Pw(unit="W") "Nominal winding losses (before temperature correction)" annotation(Placement(transformation(extent={{-140,40},{-100,80}})));
  Modelica.Blocks.Interfaces.RealInput Pc(unit="W") "Core losses" annotation(Placement(transformation(extent={{-140,-20},{-100,20}})));
  Modelica.Blocks.Interfaces.RealInput TAmb "Ambient temperature [degC]" annotation(Placement(transformation(extent={{-140,-80},{-100,-40}})));
  Modelica.Blocks.Interfaces.RealOutput Tw "Winding temperature [degC]" annotation(Placement(transformation(extent={{100,40},{140,80}})));
  Modelica.Blocks.Interfaces.RealOutput Tc "Core temperature [degC]" annotation(Placement(transformation(extent={{100,-80},{140,-40}})));'''
PAR = lambda dlg: f'''  parameter Real Gc = 25 "Convective conductance core->ambient [W/K] (fan fixed){dlg}" annotation(Dialog(group="Motor"));
  parameter Real G = 10 "Winding-core conductance [W/K]" annotation(Dialog(group="Motor"));
  parameter Real Cw = 2500 "Winding heat capacity [J/K]" annotation(Dialog(group="Motor"));
  parameter Real Cc = 25000 "Core heat capacity [J/K]" annotation(Dialog(group="Motor"));
  parameter Real Tw0 = 20 "Initial winding temperature [degC]" annotation(Dialog(group="Initialization"));
  parameter Real Tc0 = 20 "Initial core temperature [degC]" annotation(Dialog(group="Initialization"));'''


def icon(title, fill):
    return f'''Icon(graphics={{Rectangle(extent={{{{-100,100}},{{100,-100}}}}, lineColor={{0,0,127}}, fillColor={fill}, fillPattern=FillPattern.Solid, radius=12),
    Text(extent={{{{-60,30}},{{60,-30}}}}, textString="{title}", textColor={{0,0,127}}),
    Text(extent={{{{-95,70}},{{-35,50}}}}, textString="Pw"), Text(extent={{{{-95,10}},{{-35,-10}}}}, textString="Pc"), Text(extent={{{{-95,-50}},{{-35,-70}}}}, textString="TAmb"),
    Text(extent={{{{35,70}},{{95,50}}}}, textString="Tw"), Text(extent={{{{35,-50}},{{95,-70}}}}, textString="Tc"),
    Text(extent={{{{-150,150}},{{150,110}}}}, textString="%name", textColor={{0,0,255}})}})'''


guard_p = "\n".join(f'  assert({k} >= {lo:g} and {k} <= {hi:g}, "MotorThermalROM: {k} = " + String({k}) + " outside trained range {lo:g}..{hi:g}; result not validated", AssertionLevel.warning);'
                    for k, (lo, hi) in PRANGES.items())
guard_u = "\n".join(f'  assert({k} >= {lo:g} - 1e-6 and {k} <= {hi:g} + 1e-6, "MotorThermalROM: {k} outside trained range {lo:g}..{hi:g}; result not validated", AssertionLevel.warning);'
                    for k, (lo, hi) in [("Pw", RANGES["Pw"]), ("Pc", RANGES["Pc"]), ("TAmb", RANGES["Tamb"])])

QLIST = ', '.join(f'z[{i+1}]*z[{j+1}]' for i, j in zip(*IU))
rom = f'''block MotorThermalROM "Parametric neural state-space ROM of the MSL Motor thermal network (v2)"
{PAR("")}
{IN}
  constant String version = "{VERSION}";
protected
  constant Integer H = {H};
  parameter Real A[2, 9] = {arr(p["A"])};
  parameter Real b[2] = {arr(p["b"])};
  parameter Real Bq[2, 45] = {arr(p["Bq"])};
  parameter Real W1[H, 9] = {arr(p["W1"])};
  parameter Real b1[H] = {arr(p["b1"])};
  parameter Real W2[H, H] = {arr(p["W2"])};
  parameter Real b2[H] = {arr(p["b2"])};
  parameter Real W3[2, H] = {arr(p["W3"])};
  parameter Real b3[2] = {arr(p["b3"])};
  Real xn[2](start = {{(Tw0 - {X_OFF}) / {X_SC}, (Tc0 - {X_OFF}) / {X_SC}}}, each fixed = true) "normalized state";
  Real un[7] "normalized inputs and parameters";
  Real z[9]; Real q[45]; Real a1[H]; Real h1[H]; Real a2[H]; Real h2[H];
initial equation
{guard_p}
equation
{guard_u}
  assert(Tw <= {TMAX:g}, "MotorThermalROM: Tw above {TMAX:g} degC (max seen in training); result not validated", AssertionLevel.warning);
  un = {{{", ".join(f"({v} - {o:g}) / {s:g}" for v, o, s in zip(["Pw", "Pc", "TAmb"] + PNAMES, uo, us))}}};
  z = cat(1, xn, un);
  q = {{{QLIST}}};
  a1 = W1*z + b1;  h1 = {{tanh(a1[i]) for i in 1:H}};
  a2 = W2*h1 + b2; h2 = {{tanh(a2[i]) for i in 1:H}};
  der(xn) = {D_SC / X_SC}*(A*z + b + Bq*q + W3*h2 + b3);
  Tw = xn[1]*{X_SC:g} + {X_OFF:g};
  Tc = xn[2]*{X_SC:g} + {X_OFF:g};
  annotation({icon("ROM v2", "{235,245,255}")},
    Documentation(info="<html><p>{VERSION}</p><p>Validated envelope: Pw 0..1200 W, Pc 0..700 W, TAmb 0..40 degC,
    Gc 10..40 W/K, G 7..13 W/K, Cw 1750..3250 J/K, Cc 17500..32500 J/K, Tw up to {TMAX:g} degC.
    Outside it the block still runs but prints a warning.</p></html>"));
end MotorThermalROM;'''

physics = f'''model MotorPhysics "Thermal network of Modelica.Thermal.HeatTransfer.Examples.Motor as a block with signal inputs/outputs"
{PAR("; value at |dT|=40 K if freeConvection")}
  parameter Boolean freeConvection = false "true: Gc*(|Tcore-TAmb|/40)^0.25 (physics change, not in ROM training)" annotation(Dialog(group="Motor"));
{IN}
  Modelica.Thermal.HeatTransfer.Sources.PrescribedHeatFlow windingLosses(T_ref = 368.15, alpha = 3.03E-3) annotation(Placement(transformation(extent={{{{-80,50}},{{-60,70}}}})));
  Modelica.Thermal.HeatTransfer.Components.HeatCapacitor winding(C = Cw, T(start = Modelica.Units.Conversions.from_degC(Tw0), fixed = true)) annotation(Placement(transformation(extent={{{{-50,70}},{{-30,90}}}})));
  Modelica.Thermal.HeatTransfer.Components.ThermalConductor winding2core(G = G) annotation(Placement(transformation(extent={{{{-20,50}},{{0,70}}}})));
  Modelica.Thermal.HeatTransfer.Sources.PrescribedHeatFlow coreLosses annotation(Placement(transformation(extent={{{{-20,10}},{{0,30}}}})));
  Modelica.Thermal.HeatTransfer.Components.HeatCapacitor core(C = Cc, T(start = Modelica.Units.Conversions.from_degC(Tc0), fixed = true)) annotation(Placement(transformation(extent={{{{10,70}},{{30,90}}}})));
  Modelica.Thermal.HeatTransfer.Components.Convection convection annotation(Placement(transformation(extent={{{{40,50}},{{60,70}}}})));
  Modelica.Thermal.HeatTransfer.Celsius.PrescribedTemperature environment annotation(Placement(transformation(extent={{{{70,50}},{{90,70}}}}, rotation=180)));
  Modelica.Blocks.Sources.RealExpression gc(y = if freeConvection then Gc*(max(abs(core.T - environment.port.T), 0.1)/40)^0.25 else Gc) annotation(Placement(transformation(extent={{{{20,90}},{{40,110}}}})));
equation
  connect(Pw, windingLosses.Q_flow) annotation(Line(points={{{{-120,60}},{{-80,60}}}}, color={{0,0,127}}));
  connect(windingLosses.port, winding.port) annotation(Line(points={{{{-60,60}},{{-40,60}},{{-40,70}}}}, color={{191,0,0}}));
  connect(winding.port, winding2core.port_a) annotation(Line(points={{{{-40,70}},{{-40,60}},{{-20,60}}}}, color={{191,0,0}}));
  connect(winding2core.port_b, core.port) annotation(Line(points={{{{0,60}},{{20,60}},{{20,70}}}}, color={{191,0,0}}));
  connect(Pc, coreLosses.Q_flow) annotation(Line(points={{{{-120,0}},{{-30,0}},{{-30,20}},{{-20,20}}}}, color={{0,0,127}}));
  connect(coreLosses.port, core.port) annotation(Line(points={{{{0,20}},{{20,20}},{{20,70}}}}, color={{191,0,0}}));
  connect(core.port, convection.solid) annotation(Line(points={{{{20,70}},{{20,60}},{{40,60}}}}, color={{191,0,0}}));
  connect(convection.fluid, environment.port) annotation(Line(points={{{{60,60}},{{70,60}}}}, color={{191,0,0}}));
  connect(TAmb, environment.T) annotation(Line(points={{{{-120,-60}},{{96,-60}},{{96,60}},{{92,60}}}}, color={{0,0,127}}));
  connect(gc.y, convection.Gc) annotation(Line(points={{{{41,100}},{{50,100}},{{50,70}}}}, color={{0,0,127}}));
  Tw = Modelica.Units.Conversions.to_degC(winding.T);
  Tc = Modelica.Units.Conversions.to_degC(core.T);
  annotation({icon("Physics", "{255,240,230}")});
end MotorPhysics;'''

compare = f'''model Compare "Physics block vs ROM block fed by the same input table; set motor parameters here"
  parameter String fileName = Modelica.Utilities.Files.loadResource("modelica://MotorROM_v2/Resources/inputs_T1_original.txt") "tab(:,4) = [time, Pw W, Pc W, TAmb degC]";
{PAR("")}
  parameter Boolean freeConvection = false "Physics only (ROM does not know this physics)" annotation(Dialog(group="Motor"));
  Modelica.Blocks.Sources.CombiTimeTable inputs(tableOnFile = true, tableName = "tab", fileName = fileName, columns = 2:4,
    smoothness = Modelica.Blocks.Types.Smoothness.ConstantSegments, extrapolation = Modelica.Blocks.Types.Extrapolation.HoldLastPoint) annotation(Placement(transformation(extent={{{{-100,-10}},{{-80,10}}}})));
  MotorPhysics physics(Gc = Gc, G = G, Cw = Cw, Cc = Cc, Tw0 = Tw0, Tc0 = Tc0, freeConvection = freeConvection) annotation(Placement(transformation(extent={{{{-20,20}},{{20,60}}}})));
  MotorThermalROM rom(Gc = Gc, G = G, Cw = Cw, Cc = Cc, Tw0 = Tw0, Tc0 = Tc0) annotation(Placement(transformation(extent={{{{-20,-60}},{{20,-20}}}})));
  Real Tw_phys = physics.Tw; Real Tw_rom = rom.Tw; Real Tc_phys = physics.Tc; Real Tc_rom = rom.Tc;
  Real Tw_err = rom.Tw - physics.Tw "ROM error, winding [K]";
  Real Tc_err = rom.Tc - physics.Tc "ROM error, core [K]";
equation
  connect(inputs.y[1], physics.Pw) annotation(Line(points={{{{-79,0}},{{-60,0}},{{-60,52}},{{-24,52}}}}, color={{0,0,127}}));
  connect(inputs.y[2], physics.Pc) annotation(Line(points={{{{-79,0}},{{-50,0}},{{-50,40}},{{-24,40}}}}, color={{0,0,127}}));
  connect(inputs.y[3], physics.TAmb) annotation(Line(points={{{{-79,0}},{{-40,0}},{{-40,28}},{{-24,28}}}}, color={{0,0,127}}));
  connect(inputs.y[1], rom.Pw) annotation(Line(points={{{{-79,0}},{{-60,0}},{{-60,-28}},{{-24,-28}}}}, color={{0,0,127}}));
  connect(inputs.y[2], rom.Pc) annotation(Line(points={{{{-79,0}},{{-50,0}},{{-50,-40}},{{-24,-40}}}}, color={{0,0,127}}));
  connect(inputs.y[3], rom.TAmb) annotation(Line(points={{{{-79,0}},{{-40,0}},{{-40,-52}},{{-24,-52}}}}, color={{0,0,127}}));
  annotation(experiment(StopTime = 7200, Interval = 10, Tolerance = 1e-8),
    Documentation(info="<html><p>Plot Tw_phys vs Tw_rom and Tw_err. Change Gc, G, Cw, Cc, Tw0, Tc0 or fileName to run your own test.</p></html>"));
end Compare;'''

example = '''model Example_ROM_block "ROM block alone, driven like the original MSL Motor example"
  Modelica.Blocks.Sources.CombiTimeTable lossTable(extrapolation = Modelica.Blocks.Types.Extrapolation.Periodic,
    smoothness = Modelica.Blocks.Types.Smoothness.ConstantSegments, table = [0,100,500; 360,1000,500; 600,100,500]) annotation(Placement(transformation(extent={{-80,10},{-60,30}})));
  Modelica.Blocks.Sources.Constant ambient(k = 20) "degC" annotation(Placement(transformation(extent={{-80,-40},{-60,-20}})));
  MotorThermalROM rom annotation(Placement(transformation(extent={{-20,-20},{20,20}})));
equation
  connect(lossTable.y[1], rom.Pw) annotation(Line(points={{-59,20},{-40,20},{-40,12},{-24,12}}, color={0,0,127}));
  connect(lossTable.y[2], rom.Pc) annotation(Line(points={{-59,20},{-40,20},{-40,0},{-24,0}}, color={0,0,127}));
  connect(ambient.y, rom.TAmb) annotation(Line(points={{-59,-30},{-40,-30},{-40,-12},{-24,-12}}, color={0,0,127}));
  annotation(experiment(StopTime = 7200, Interval = 10));
end Example_ROM_block;'''

case_mo, chk = [], []
for name, (U, x0, pp, desc) in cases().items():
    tab = np.column_stack([np.arange(len(U)) * DT, U])
    with open(f"{OUT}/Resources/inputs_{name}.txt", "w") as fh:
        fh.write(f"#1\ndouble tab({len(tab)},4)\n"); np.savetxt(fh, tab, fmt="%.10g")
    mods = [f'fileName = Modelica.Utilities.Files.loadResource("modelica://MotorROM_v2/Resources/inputs_{name}.txt")', f"Tw0 = {x0[0]}", f"Tc0 = {x0[1]}"]
    mods += [f"{k} = {v:.17g}" for k, v in pp.items() if k in PNAMES] + (["freeConvection = true"] if pp.get("free_conv") else [])
    case_mo.append(f'model {name} "{desc}"\n  extends Compare({", ".join(mods)});\n  annotation(experiment(StopTime = {len(U)*DT:g}, Interval = {DT:g}, Tolerance = 1e-8));\nend {name};')
    # export check: continuous ROM (fine RK4 on the mirrored equations) vs trained ROM
    Ur = rom_inputs(U, pp); un_all = (Ur - uo) / us; xn = (np.array(x0, float) - X_OFF) / X_SC; Y = [xn.copy()]; h = DT / 20
    for u in un_all:
        for _ in range(20):
            k1 = f_np(xn, u); k2 = f_np(xn + h/2*k1, u); k3 = f_np(xn + h/2*k2, u); k4 = f_np(xn + h*k3, u); xn = xn + h/6*(k1 + 2*k2 + 2*k3 + k4)
        Y.append(xn.copy())
    chk.append((name, np.abs(np.array(Y) * X_SC + X_OFF - predict("nss", pickle.load(open("results/nss.pkl", "rb")), Ur, x0)).max()))

pkg = ('package MotorROM_v2 "v2: parametric time-series ROM of Modelica.Thermal.HeatTransfer.Examples.Motor (MSL 4.x)"\n'
       + "\n\n".join([rom, physics, compare, example] + case_mo)
       + '\n  annotation(uses(Modelica(version="4.0.0")));\nend MotorROM_v2;\n')
open(f"{OUT}/package.mo", "w").write(pkg)
print("export check, max |continuous ROM - trained ROM| degC:", f"{max(c for _, c in chk):.5f}", "over", len(chk), "cases")
