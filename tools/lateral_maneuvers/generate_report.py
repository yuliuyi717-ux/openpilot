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

from openpilot.selfdrive.controls.lib.drive_helpers import MAX_LATERAL_JERK, MAX_LATERAL_JERK_DOWN
from openpilot.tools.lateral_maneuvers.lateral_score import compute_score
from openpilot.tools.lib.logreader import LogReader
from openpilot.system.hardware.hw import Paths


# Maneuvers where cross-time circles make sense (discrete step transitions)
_STEP_KEYWORDS = ('Step', 'Reversal', 'Multi-step', 'Pulse')


def _is_step_maneuver(description):
  return any(kw in description for kw in _STEP_KEYWORDS)


def compute_cross_times(t_plan, desired_plan, t_cs, actual_cs):
  """Detect step transitions in desired curvature and find cross times in actual.

  Returns list of dicts with keys: time (seconds), direction ('up'/'down'), step_time, target.
  """
  cross_times = []
  desired_arr = np.array(desired_plan)
  t_plan_arr = np.array(t_plan)
  actual_arr = np.array(actual_cs)
  t_cs_arr = np.array(t_cs)

  if len(desired_arr) < 2 or len(actual_arr) < 2:
    return cross_times

  # Detect large step changes in desired curvature
  diffs = np.abs(np.diff(desired_arr))
  step_indices = np.where(diffs > 0.0002)[0]  # 0.0002 1/m minimum step

  for idx in step_indices:
    step_time = t_plan_arr[idx + 1]
    target = desired_arr[idx + 1]
    pre_value = desired_arr[idx]

    # Find actual curvature at step time
    cs_start_idx = np.searchsorted(t_cs_arr, step_time)
    if cs_start_idx >= len(actual_arr):
      continue

    actual_at_step = actual_arr[max(0, cs_start_idx - 1)]
    stepping_up = target > actual_at_step

    # Search for crossing in actual curvature after the step
    search_window = actual_arr[cs_start_idx:]
    search_times = t_cs_arr[cs_start_idx:]

    if stepping_up:
      crossings = np.where(search_window >= target)[0]
    else:
      crossings = np.where(search_window <= target)[0]

    direction = "up" if target > pre_value else "down"
    if len(crossings) > 0:
      cross_times.append({'time': search_times[crossings[0]] - step_time, 'direction': direction})
    else:
      cross_times.append({'time': float('nan'), 'direction': direction})

  return cross_times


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
  _p = "style='padding: 4px 12px;'"
  builder.append(
    "<details open><summary><h3 style='display: inline-block;'>Scoring</h3></summary>" +
    "<table style='border-collapse: collapse; margin: 10px 0;'>" +
    f"<tr><td {_p}><b>RMSE (1/m)</b></td><td {_p}>Curvature tracking error. Lower is better.</td></tr>" +
    f"<tr><td {_p}><b>Cost</b></td>" +
    f"<td {_p}>Controls challenge score (a_lat = &kappa; &times; v&sup2;). Lower is better.</td></tr>" +
    "</table></details>\n")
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

      # make time relative seconds (common t0 so cross-time computation is aligned)
      t0 = min(t_carControl[0], t_carState[0], t_controlsState[0], t_lateralPlan[0])
      t_carControl = [(t - t0) / 1e9 for t in t_carControl]
      t_carState = [(t - t0) / 1e9 for t in t_carState]
      t_controlsState = [(t - t0) / 1e9 for t in t_controlsState]
      t_lateralPlan = [(t - t0) / 1e9 for t in t_lateralPlan]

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
      tracking = score["tracking_cost"]
      jerk = score["jerk_cost"]
      # Curvature cross time (only for step-type maneuvers)
      cross_up = []
      cross_down = []
      cross_str = ''
      if _is_step_maneuver(description):
        cross_times = compute_cross_times(t_lateralPlan, [m.desiredCurvature for m in lateralPlan],
                                           t_controlsState, [m.curvature for m in controlsState])
        cross_up = [c['time'] for c in cross_times if c['direction'] == 'up' and np.isfinite(c['time'])]
        cross_down = [c['time'] for c in cross_times if c['direction'] == 'down' and np.isfinite(c['time'])]
        if cross_up:
          cross_str += f', cross(up): {np.mean(cross_up):.3f}s'
        if cross_down:
          cross_str += f', cross(down): {np.mean(cross_down):.3f}s'

      builder.append(f'<h3 style="font-weight: normal">RMSE: {rmse:.4f} 1/m, cost: {total:.4f}'
                     + f' <small>(tracking: {tracking:.2f}, jerk: {jerk:.2f}{cross_str})</small></h3>')
      if maneuver_valid:
        score['cross_up'] = cross_up
        score['cross_down'] = cross_down
        maneuver_scores[description].append(score)

      # Compute curvature rate for bottleneck overlay
      actual_curv_arr = np.array([m.curvature for m in controlsState])
      t_cs_arr = np.array(t_controlsState)
      curv_rate = np.diff(actual_curv_arr) / np.maximum(np.diff(t_cs_arr), 1e-6)
      t_curv_rate = t_cs_arr[:-1]

      # Controlsd limit at mean speed
      mean_v = np.mean(v_ego_arr) if len(v_ego_arr) > 0 else 15.0
      v_sq = max(mean_v, 1.0) ** 2
      controlsd_limit_up = MAX_LATERAL_JERK / v_sq
      controlsd_limit_down = MAX_LATERAL_JERK_DOWN / v_sq

      plt.rcParams['font.size'] = 40
      fig = plt.figure(figsize=(30, 32))
      ax = fig.subplots(5, 1, sharex=True, gridspec_kw={'height_ratios': [5, 3, 3, 1, 1]})

      ax[0].grid(linewidth=4)
      ax[0].plot(t_lateralPlan, [m.desiredCurvature for m in lateralPlan], label='desiredCurvature', linewidth=6)
      ax[0].plot(t_controlsState, [m.curvature for m in controlsState], label='actualCurvature', linewidth=6)
      ax[0].set_ylabel('Curvature (1/m)')
      ax[0].legend(prop={'size': 30})

      # Draw circles at threshold crossing points (only for step-type maneuvers)
      if _is_step_maneuver(description):
        desired_plan_arr = np.array([m.desiredCurvature for m in lateralPlan])
        t_plan_arr = np.array(t_lateralPlan)
        actual_cs_arr = np.array([m.curvature for m in controlsState])
        t_cs_arr_plot = np.array(t_controlsState)
        diffs_plot = np.abs(np.diff(desired_plan_arr))
        step_indices_plot = np.where(diffs_plot > 0.0002)[0]
        for idx in step_indices_plot:
          step_time = t_plan_arr[idx + 1]
          target = desired_plan_arr[idx + 1]
          cs_start = np.searchsorted(t_cs_arr_plot, step_time)
          if cs_start >= len(actual_cs_arr):
            continue
          actual_at_step = actual_cs_arr[max(0, cs_start - 1)]
          search_window = actual_cs_arr[cs_start:]
          search_times = t_cs_arr_plot[cs_start:]
          if target > actual_at_step:
            crossings = np.where(search_window >= target)[0]
          else:
            crossings = np.where(search_window <= target)[0]
          if len(crossings) > 0:
            cx_t = search_times[crossings[0]]
            ax[0].plot(cx_t, target, marker='o', markersize=50, markeredgewidth=7, markeredgecolor='black', markerfacecolor='None')

      # Curvature rate with controlsd limit overlay
      ax[1].grid(linewidth=4)
      ax[1].plot(t_curv_rate, curv_rate, label='curvature rate', linewidth=4, alpha=0.8)
      ax[1].axhline(y=controlsd_limit_up, color='green', linestyle='--', linewidth=4,
                     label=f'controlsd limit up ({controlsd_limit_up:.4f})')
      ax[1].axhline(y=-controlsd_limit_up, color='green', linestyle='--', linewidth=4)
      ax[1].axhline(y=controlsd_limit_down, color='orange', linestyle='--', linewidth=4,
                     label=f'controlsd limit down ({controlsd_limit_down:.4f})')
      ax[1].axhline(y=-controlsd_limit_down, color='orange', linestyle='--', linewidth=4)
      ax[1].set_ylabel('Curvature rate (1/m/s)')
      ax[1].legend(prop={'size': 25})

      ax[2].grid(linewidth=4)
      ax[2].plot(t_carState, [m.vEgo for m in carState], 'g', label='vEgo', linewidth=6)
      ax[2].set_ylabel('Velocity (m/s)')
      ax[2].legend()

      ax[3].plot(t_carState, [m.steeringPressed for m in carState], label='steeringPressed', linewidth=6)
      ax[4].plot(t_carControl, latActive, label='latActive', linewidth=6)
      for i in (3, 4):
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
  cols = ['maneuver', 'runs', 'mean RMSE (1/m)', 'mean cost', 'rise time', 'fall time']
  table = []
  for description, runs in maneuvers:
    scores = maneuver_scores[description]
    row = [description, len(runs)]
    if scores:
      mean_rmse = np.mean([s.get('tracking_rmse', float('nan')) for s in scores])
      mean_cost = np.mean([s['total_cost'] for s in scores])
      row.append(f'{mean_rmse:.4f}')
      row.append(f'{mean_cost:.4f}')
      # Cross times (rise/fall)
      all_up = [t for s in scores for t in s.get('cross_up', [])]
      all_down = [t for s in scores for t in s.get('cross_down', [])]
      row.append(f'{np.mean(all_up):.3f}s' if all_up else '-')
      row.append(f'{np.mean(all_down):.3f}s' if all_down else '-')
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
