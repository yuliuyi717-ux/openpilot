#!/usr/bin/env python3
import argparse
import base64
import io
import os
import pprint
import webbrowser
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from openpilot.common.utils import tabulate

from openpilot.tools.lateral_maneuvers.lateral_score import compute_score
from openpilot.tools.lib.logreader import LogReader
from openpilot.system.hardware.hw import Paths


RATING_COLORS = {'excellent': '#2e7d32', 'good': '#558b2f', 'fair': '#f57f17', 'poor': '#c62828'}


def rmse_rating(rmse_km):
  if rmse_km < 0.5:
    return 'excellent'
  if rmse_km < 1.0:
    return 'good'
  if rmse_km < 2.0:
    return 'fair'
  return 'poor'


def cost_rating(cost):
  if cost < 5:
    return 'excellent'
  if cost < 20:
    return 'good'
  if cost < 50:
    return 'fair'
  return 'poor'


def colored(value, rating):
  return f'<span style="color: {RATING_COLORS[rating]}; font-weight: bold">{value}</span>'


def _rating_cell(label, rating):
  return f'<td style="padding: 4px 12px; color: {RATING_COLORS[rating]}">{label}</td>'


def _build_explainer():
  _p = "style='padding: 4px 12px;'"
  rating_rows = [
    ('&lt; 0.5 1/km', 'Excellent', 'excellent', '&lt; 5', 'Excellent', 'excellent'),
    ('0.5 &ndash; 1.0', 'Good', 'good', '5 &ndash; 20', 'Good', 'good'),
    ('1.0 &ndash; 2.0', 'Fair', 'fair', '20 &ndash; 50', 'Fair', 'fair'),
    ('&gt; 2.0', 'Poor', 'poor', '&gt; 50', 'Poor', 'poor'),
  ]
  parts = [
    "<details open><summary><h3 style='display: inline-block;'>Scoring</h3></summary>",
    "<table style='border-collapse: collapse; margin: 10px 0;'>",
    f"<tr><td {_p}><b>RMSE (1/km)</b></td><td {_p}>Curvature tracking error. Lower is better.</td></tr>",
    f"<tr><td {_p}><b>Cost</b></td>",
    f"<td {_p}>Controls challenge score (a_lat = &kappa; &times; v&sup2;). Lower is better.</td></tr>",
    "</table>",
    "<table style='border-collapse: collapse; margin: 10px 0;'>",
    f"<tr><th {_p}>RMSE</th><th {_p}>Quality</th><th {_p}>Cost</th><th {_p}>Quality</th></tr>",
  ]
  for r, rl, rc, c, cl, cc in rating_rows:
    parts.append(f"<tr>{_rating_cell(r, rc)}{_rating_cell(rl, rc)}{_rating_cell(c, cc)}{_rating_cell(cl, cc)}</tr>")
  parts.append("</table></details>\n")
  return "\n".join(parts)


SCORE_EXPLAINER = _build_explainer()


def format_car_params(CP):
  return pprint.pformat({k: v for k, v in CP.to_dict().items() if not k.endswith('DEPRECATED')}, indent=2)


def report(platform, route, _description, CP, ID, maneuvers):
  output_path = Path(__file__).resolve().parent / "lateral_reports"
  output_fn = output_path / f"{platform}_{route.replace('/', '_')}.html"
  output_path.mkdir(exist_ok=True)
  maneuver_scores = defaultdict(list)

  builder = [
    "<style>summary { cursor: pointer; }\n td, th { padding: 8px; } </style>\n",
    "<h1>Lateral maneuver report</h1>\n",
    f"<h3>{platform}</h3>\n",
    f"<h3>{route}</h3>\n",
    f"<h3>{ID.gitCommit}, {ID.gitBranch}, {ID.gitRemote}</h3>\n",
  ]
  if _description is not None:
    builder.append(f"<h3>Description: {_description}</h3>\n")
  builder.append(f"<details><summary><h3 style='display: inline-block;'>CarParams</h3></summary><pre>{format_car_params(CP)}</pre></details>\n")
  builder.append(SCORE_EXPLAINER)
  builder.append('{ summary }')  # to be replaced below
  for description, runs in maneuvers:
    print(f'plotting maneuver: {description}, runs: {len(runs)}')
    builder.append("<div style='border-top: 1px solid #000; margin: 20px 0;'></div>\n")
    builder.append(f"<h2>{description}</h2>\n")
    for run, msgs in enumerate(runs):
      t_carControl, carControl = zip(*[(m.logMonoTime, m.carControl) for m in msgs if m.which() == 'carControl'], strict=True)
      t_carState, carState = zip(*[(m.logMonoTime, m.carState) for m in msgs if m.which() == 'carState'], strict=True)
      t_controlsState, controlsState = zip(*[(m.logMonoTime, m.controlsState) for m in msgs if m.which() == 'controlsState'], strict=True)
      t_lateralPlan, lateralPlan = zip(*[(m.logMonoTime, m.lateralManeuverPlan) for m in msgs if m.which() == 'lateralManeuverPlan'], strict=True)

      # make time relative seconds
      t_carControl = [(t - t_carControl[0]) / 1e9 for t in t_carControl]
      t_carState = [(t - t_carState[0]) / 1e9 for t in t_carState]
      t_controlsState = [(t - t_controlsState[0]) / 1e9 for t in t_controlsState]
      t_lateralPlan = [(t - t_lateralPlan[0]) / 1e9 for t in t_lateralPlan]

      # maneuver validity: exclude runs where lat control dropped or driver overrode
      latActive = [m.latActive for m in carControl]
      steering_pressed = [m.steeringPressed for m in carState]
      maneuver_valid = all(latActive) and not any(steering_pressed)

      invalid_reasons = []
      if not all(latActive):
        invalid_reasons.append("lat inactive")
      if any(steering_pressed):
        invalid_reasons.append("steering override")

      _open = 'open' if maneuver_valid else ''
      title = f'Run #{int(run)+1}'
      if invalid_reasons:
        title += f' <span style="color: red">({", ".join(invalid_reasons)})</span>'

      builder.append(f"<details {_open}><summary><h3 style='display: inline-block;'>{title}</h3></summary>\n")

      # score on frames without steering override
      desired_arr = np.array([m.desiredCurvature for m in controlsState])
      actual_arr = np.array([m.curvature for m in controlsState])
      raw_t_cs = [m.logMonoTime for m in msgs if m.which() == 'controlsState']
      raw_t_car = [m.logMonoTime for m in msgs if m.which() == 'carState']
      pressed_interp = np.interp(raw_t_cs, raw_t_car, [float(m.steeringPressed) for m in carState]) > 0.5
      v_ego_arr = np.interp(raw_t_cs, raw_t_car, [m.vEgo for m in carState])
      mask = ~pressed_interp
      dt = np.median(np.diff(t_controlsState)) if len(t_controlsState) > 1 else 0.05
      score = compute_score(desired_arr[mask], actual_arr[mask], dt, v_ego_arr[mask])
      rmse = score.get("tracking_rmse", float('nan'))
      total = score["total_cost"]
      rmse_km = rmse * 1000
      rmse_str = colored(f'{rmse_km:.2f} 1/km', rmse_rating(rmse_km))
      cost_str = colored(f'{total:.4f}', cost_rating(total))
      tracking = score["tracking_cost"]
      jerk = score["jerk_cost"]
      builder.append(f'<h3 style="font-weight: normal">RMSE: {rmse_str}, cost: {cost_str}'
                     + f' <small>(tracking: {tracking:.2f}, jerk: {jerk:.2f})</small></h3>')
      if maneuver_valid:
        maneuver_scores[description].append(score)

      plt.rcParams['font.size'] = 40
      fig = plt.figure(figsize=(30, 26))
      ax = fig.subplots(4, 1, sharex=True, gridspec_kw={'height_ratios': [5, 3, 1, 1]})

      ax[0].grid(linewidth=4)
      ax[0].plot(t_lateralPlan, [m.desiredCurvature for m in lateralPlan], label='desiredCurvature', linewidth=6)
      ax[0].plot(t_controlsState, [m.curvature for m in controlsState], label='actualCurvature', linewidth=6)
      ax[0].set_ylabel('Curvature (1/m)')
      ax[0].legend(prop={'size': 30})

      ax[1].grid(linewidth=4)
      ax[1].plot(t_carState, [m.vEgo for m in carState], 'g', label='vEgo', linewidth=6)
      ax[1].set_ylabel('Velocity (m/s)')
      ax[1].legend()

      ax[2].plot(t_carState, [m.steeringPressed for m in carState], label='steeringPressed', linewidth=6)
      ax[3].plot(t_carControl, latActive, label='latActive', linewidth=6)
      for i in (2, 3):
        ax[i].set_yticks([0, 1], minor=False)
        ax[i].set_ylim(-1, 2)
        ax[i].legend()

      ax[-1].set_xlabel("Time (s)")
      fig.tight_layout()

      buffer = io.BytesIO()
      fig.savefig(buffer, format='webp')
      plt.close(fig)
      buffer.seek(0)
      builder.append(f"<img src='data:image/webp;base64,{base64.b64encode(buffer.getvalue()).decode()}' style='width:100%; max-width:800px;'>\n")
      builder.append("</details>\n")

  summary = ["<h2>Summary</h2>\n"]
  cols = ['maneuver', 'runs', 'mean RMSE (1/km)', 'mean cost']
  table = []
  for description, runs in maneuvers:
    scores = maneuver_scores[description]
    row = [description, len(runs)]
    if scores:
      mean_rmse_km = np.mean([s.get('tracking_rmse', float('nan')) for s in scores]) * 1000
      mean_cost = np.mean([s['total_cost'] for s in scores])
      row.append(colored(f'{mean_rmse_km:.2f}', rmse_rating(mean_rmse_km)))
      row.append(colored(f'{mean_cost:.4f}', cost_rating(mean_cost)))
    table.append(row)
  summary.append(tabulate(table, headers=cols, tablefmt='html', numalign='left') + '\n')

  sum_idx = builder.index('{ summary }')
  builder[sum_idx:sum_idx + 1] = summary

  with open(output_fn, "w") as f:
    f.write(''.join(builder))

  print(f"\nOpening report: {output_fn}\n")
  webbrowser.open_new_tab(str(output_fn))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='Generate lateral maneuver report from route')
  parser.add_argument('route', type=str, help='Route name (e.g. 00000000--5f742174be)')
  parser.add_argument('description', type=str, nargs='?')

  args = parser.parse_args()

  if '/' in args.route or '|' in args.route:
    lr = LogReader(args.route)
  else:
    segs = sorted([seg for seg in os.listdir(Paths.log_root()) if args.route in seg])
    lr = LogReader([os.path.join(Paths.log_root(), seg, 'rlog.zst') for seg in segs])

  CP = lr.first('carParams')
  ID = lr.first('initData')
  platform = CP.carFingerprint
  print('processing report for', platform)

  maneuvers: list[tuple[str, list[list]]] = []
  active_prev = False
  description_prev = None

  for msg in lr:
    if msg.which() == 'alertDebug':
      active = 'Maneuver Active' in msg.alertDebug.alertText1
      if active and not active_prev:
        if msg.alertDebug.alertText2 == description_prev:
          maneuvers[-1][1].append([])
        else:
          maneuvers.append((msg.alertDebug.alertText2, [[]]))
        description_prev = maneuvers[-1][0]
      active_prev = active

    if active_prev:
      maneuvers[-1][1][-1].append(msg)

  report(platform, args.route, args.description, CP, ID, maneuvers)
