#!/usr/bin/env python3
"""
Lateral control quality scoring tool.

Applies the controls challenge cost function to arbitrary openpilot routes.
Scores curvature tracking error and jerk across speed/curvature bins.

Usage:
  uv run python tools/lateral_maneuvers/lateral_score.py <route>
  uv run python tools/lateral_maneuvers/lateral_score.py <route> --report
"""
import argparse
import base64
import io
import os
import numpy as np
import pprint
import webbrowser
from pathlib import Path

from openpilot.common.utils import tabulate
from openpilot.tools.lib.logreader import LogReader
from openpilot.system.hardware.hw import Paths

SPEED_BINS = [0, 5, 10, 15, 20, 25, 30, 35, 45]  # m/s
CURVATURE_BINS = [0, 0.002, 0.005, 0.01, 0.02, 0.05]  # 1/m (absolute)


def extract_lateral_signals(lr):
  """Extract time-aligned lateral control signals from a log."""
  t_cs, desired_curv, actual_curv = [], [], []
  t_car, v_ego, lat_active, steering_pressed = [], [], [], []
  t_lp, steer_ratio, stiffness = [], [], []

  for msg in lr:
    w = msg.which()
    if w == 'controlsState':
      cs = msg.controlsState
      t_cs.append(msg.logMonoTime * 1e-9)
      desired_curv.append(cs.desiredCurvature)
      actual_curv.append(cs.curvature)
    elif w == 'carState':
      s = msg.carState
      t_car.append(msg.logMonoTime * 1e-9)
      v_ego.append(s.vEgo)
      steering_pressed.append(s.steeringPressed)
    elif w == 'carControl':
      t_car_ctrl = msg.logMonoTime * 1e-9
      lat_active.append((t_car_ctrl, msg.carControl.latActive))
    elif w == 'liveParameters':
      lp = msg.liveParameters
      t_lp.append(msg.logMonoTime * 1e-9)
      steer_ratio.append(lp.steerRatio)
      stiffness.append(lp.stiffnessFactor)

  t_cs = np.array(t_cs)
  desired_curv = np.array(desired_curv)
  actual_curv = np.array(actual_curv)
  t_car = np.array(t_car)
  v_ego = np.array(v_ego)
  steering_pressed = np.array(steering_pressed)

  # interpolate vEgo and latActive onto controlsState timestamps
  v_ego_interp = np.interp(t_cs, t_car, v_ego) if len(t_car) > 0 else np.zeros_like(t_cs)
  steering_pressed_interp = np.interp(t_cs, t_car, steering_pressed.astype(float)) > 0.5 if len(t_car) > 0 else np.zeros_like(t_cs, dtype=bool)

  if lat_active:
    lat_t, lat_v = zip(*lat_active, strict=True)
    lat_active_interp = np.interp(t_cs, np.array(lat_t), np.array(lat_v, dtype=float)) > 0.5
  else:
    lat_active_interp = np.zeros_like(t_cs, dtype=bool)

  return {
    't': t_cs,
    'desired_curvature': desired_curv,
    'actual_curvature': actual_curv,
    'v_ego': v_ego_interp,
    'lat_active': lat_active_interp,
    'steering_pressed': steering_pressed_interp,
    'steer_ratio': np.array(steer_ratio),
    'stiffness': np.array(stiffness),
  }


def compute_score(desired, actual, dt, v_ego=None):
  """Controls challenge cost function.

  Converts curvature to lateral acceleration (a_lat = κ × v²) when v_ego
  is provided, so cost numbers are directly comparable to the comma controls
  challenge. Falls back to raw curvature if v_ego is not available.

  lataccel_cost = mean((actual - desired)^2) * 100
  jerk_cost     = mean((diff(actual) / dt)^2) * 100
  total_cost    = 50 * lataccel_cost + jerk_cost
  """
  if len(desired) < 2:
    return {'tracking_cost': np.nan, 'jerk_cost': np.nan, 'total_cost': np.nan, 'n': len(desired)}

  # curvature RMSE (always in 1/m, speed-independent)
  curvature_error = actual - desired
  curvature_rmse = float(np.sqrt(np.mean(curvature_error ** 2)))

  # cost in lateral acceleration space (comparable to controls challenge)
  if v_ego is not None:
    v2 = np.maximum(v_ego, 1.0) ** 2
    desired_lat = desired * v2
    actual_lat = actual * v2
  else:
    desired_lat = desired
    actual_lat = actual

  lat_error = actual_lat - desired_lat
  tracking_cost = np.mean(lat_error ** 2) * 100

  jerk = np.diff(actual_lat) / dt
  jerk_cost = np.mean(jerk ** 2) * 100

  total_cost = 50 * tracking_cost + jerk_cost

  return {
    'tracking_cost': tracking_cost,
    'jerk_cost': jerk_cost,
    'total_cost': total_cost,
    'tracking_rmse': curvature_rmse,
    'n': len(desired),
  }


def score_route(signals):
  """Score a route, broken down by speed and curvature bins."""
  t = signals['t']
  desired = signals['desired_curvature']
  actual = signals['actual_curvature']
  v = signals['v_ego']
  active = signals['lat_active']
  pressed = signals['steering_pressed']

  # filter: only score when lat control is active and driver isn't overriding
  mask = active & ~pressed
  if mask.sum() < 10:
    return None

  t, desired, actual, v = t[mask], desired[mask], actual[mask], v[mask]
  dt = np.median(np.diff(t))

  # overall score
  overall = compute_score(desired, actual, dt, v)

  # by speed bin
  speed_scores = {}
  for i in range(len(SPEED_BINS) - 1):
    lo, hi = SPEED_BINS[i], SPEED_BINS[i + 1]
    m = (v >= lo) & (v < hi)
    if m.sum() >= 10:
      speed_scores[f'{lo}-{hi} m/s'] = compute_score(desired[m], actual[m], dt, v[m])

  # by curvature magnitude bin
  curv_scores = {}
  abs_desired = np.abs(desired)
  for i in range(len(CURVATURE_BINS) - 1):
    lo, hi = CURVATURE_BINS[i], CURVATURE_BINS[i + 1]
    m = (abs_desired >= lo) & (abs_desired < hi)
    if m.sum() >= 10:
      curv_scores[f'{lo:.3f}-{hi:.3f} 1/m'] = compute_score(desired[m], actual[m], dt, v[m])

  return {
    'overall': overall,
    'by_speed': speed_scores,
    'by_curvature': curv_scores,
    'dt': dt,
    'active_seconds': mask.sum() * dt,
    'total_seconds': len(signals['t']) * dt,
  }


def format_score_table(scores_dict, label):
  """Format a dict of {bin_name: score_dict} into a table."""
  cols = [label, 'total_cost', 'tracking', 'jerk', 'rmse (1/km)', 'samples']
  rows = []
  for name, s in sorted(scores_dict.items()):
    rows.append([name, f'{s["total_cost"]:.4f}', f'{s["tracking_cost"]:.6f}',
                 f'{s["jerk_cost"]:.4f}', f'{s["tracking_rmse"] * 1000:.2f}', s['n']])
  return tabulate(rows, headers=cols, tablefmt='simple', numalign='right')


def print_results(results, platform):
  """Print scoring results to stdout."""
  o = results['overall']
  print(f'\n{"=" * 60}')
  print(f'Lateral Control Score: {platform}')
  print(f'{"=" * 60}')
  print(f'Active: {results["active_seconds"]:.0f}s / {results["total_seconds"]:.0f}s')
  print(f'Sample rate: {1/results["dt"]:.0f} Hz')
  print('\nOverall:')
  print(f'  total_cost:    {o["total_cost"]:.4f}')
  print(f'  tracking_cost: {o["tracking_cost"]:.6f}')
  print(f'  jerk_cost:     {o["jerk_cost"]:.4f}')
  print(f'  tracking RMSE: {o["tracking_rmse"] * 1000:.2f} 1/km')
  print(f'  samples:       {o["n"]}')

  if results['by_speed']:
    print('\nBy speed:')
    print(format_score_table(results['by_speed'], 'speed'))

  if results['by_curvature']:
    print('\nBy curvature magnitude:')
    print(format_score_table(results['by_curvature'], 'curvature'))


def generate_report(signals, results, platform, route, CP, ID):
  """Generate HTML report with plots."""
  import matplotlib.pyplot as plt

  output_path = Path(__file__).resolve().parent / "lateral_reports"
  output_fn = output_path / f"score_{platform}_{route.replace('/', '_')}.html"
  output_path.mkdir(exist_ok=True)

  def format_car_params(cp):
    return pprint.pformat({k: v for k, v in cp.to_dict().items() if not k.endswith('DEPRECATED')}, indent=2)

  o = results['overall']
  style = "<style>td, th { padding: 8px; } summary { cursor: pointer; } table { border-collapse: collapse; } td, th { border: 1px solid #ccc; }</style>\n"
  builder = [
    style,
    "<h1>Lateral Control Quality Score</h1>\n",
    f"<h3>{platform}</h3>\n",
    f"<h3>{route}</h3>\n",
    f"<h3>{ID.gitCommit}, {ID.gitBranch}, {ID.gitRemote}</h3>\n",
    f"<h2>Overall: {o['total_cost']:.4f}</h2>\n",
    f"<p>tracking={o['tracking_cost']:.6f}, jerk={o['jerk_cost']:.4f}, RMSE={o['tracking_rmse'] * 1000:.2f} 1/km, "
    + f"active={results['active_seconds']:.0f}s</p>\n",
    f"<details><summary><h3 style='display:inline-block'>CarParams</h3></summary><pre>{format_car_params(CP)}</pre></details>\n",
  ]

  # summary tables
  if results['by_speed']:
    builder.append("<h2>By Speed</h2>\n")
    builder.append(tabulate(
      [[name, f'{s["total_cost"]:.4f}', f'{s["tracking_cost"]:.6f}', f'{s["jerk_cost"]:.4f}',
        f'{s["tracking_rmse"] * 1000:.2f}', s['n']] for name, s in sorted(results['by_speed'].items())],
      headers=['speed', 'total', 'tracking', 'jerk', 'rmse (1/km)', 'n'], tablefmt='html', numalign='right') + '\n')

  if results['by_curvature']:
    builder.append("<h2>By Curvature</h2>\n")
    builder.append(tabulate(
      [[name, f'{s["total_cost"]:.4f}', f'{s["tracking_cost"]:.6f}', f'{s["jerk_cost"]:.4f}',
        f'{s["tracking_rmse"] * 1000:.2f}', s['n']] for name, s in sorted(results['by_curvature'].items())],
      headers=['curvature', 'total', 'tracking', 'jerk', 'rmse (1/km)', 'n'], tablefmt='html', numalign='right') + '\n')

  # time series plot
  t = signals['t']
  mask = signals['lat_active'] & ~signals['steering_pressed']
  t0 = t[0] if len(t) > 0 else 0
  t_rel = t - t0

  plt.rcParams['font.size'] = 14
  fig, axes = plt.subplots(4, 1, figsize=(20, 14), sharex=True, gridspec_kw={'height_ratios': [4, 2, 2, 1]})

  # curvature tracking
  axes[0].plot(t_rel, signals['desired_curvature'], label='desired', alpha=0.8, linewidth=0.5)
  axes[0].plot(t_rel, signals['actual_curvature'], label='actual', alpha=0.8, linewidth=0.5)
  axes[0].set_ylabel('Curvature (1/m)')
  axes[0].legend()
  axes[0].grid(True, alpha=0.3)

  # tracking error
  error = signals['actual_curvature'] - signals['desired_curvature']
  error[~mask] = np.nan
  axes[1].plot(t_rel, error, 'r', linewidth=0.5, alpha=0.8)
  axes[1].set_ylabel('Tracking error (1/m)')
  axes[1].grid(True, alpha=0.3)

  # speed
  axes[2].plot(t_rel, signals['v_ego'], 'g', linewidth=0.5)
  axes[2].set_ylabel('Speed (m/s)')
  axes[2].grid(True, alpha=0.3)

  # active
  axes[3].fill_between(t_rel, mask.astype(float), alpha=0.5, label='active & !pressed')
  axes[3].set_ylabel('Active')
  axes[3].set_xlabel('Time (s)')
  axes[3].set_ylim(-0.1, 1.1)

  fig.tight_layout()
  buffer = io.BytesIO()
  fig.savefig(buffer, format='webp')
  plt.close(fig)
  buffer.seek(0)
  builder.append("<h2>Time Series</h2>\n")
  builder.append(f"<img src='data:image/webp;base64,{base64.b64encode(buffer.getvalue()).decode()}' style='width:100%;max-width:1200px'>\n")

  # paramsd plot if available
  if len(signals['steer_ratio']) > 0:
    fig2, ax2 = plt.subplots(2, 1, figsize=(20, 6), sharex=True)
    ax2[0].plot(signals['steer_ratio'], linewidth=0.5)
    ax2[0].set_ylabel('steerRatio')
    ax2[0].grid(True, alpha=0.3)
    ax2[1].plot(signals['stiffness'], linewidth=0.5)
    ax2[1].set_ylabel('stiffnessFactor')
    ax2[1].set_xlabel('Sample')
    ax2[1].grid(True, alpha=0.3)
    fig2.tight_layout()
    buffer2 = io.BytesIO()
    fig2.savefig(buffer2, format='webp')
    plt.close(fig2)
    buffer2.seek(0)
    builder.append("<h2>Learned Parameters (paramsd)</h2>\n")
    builder.append(f"<img src='data:image/webp;base64,{base64.b64encode(buffer2.getvalue()).decode()}' style='width:100%;max-width:1200px'>\n")

  with open(output_fn, "w") as f:
    f.write(''.join(builder))

  print(f"\nReport: {output_fn}")
  webbrowser.open_new_tab(str(output_fn))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='Score lateral control quality on any route')
  parser.add_argument('route', type=str, help='Route (local name, dongle_id|timestamp, or full path)')
  parser.add_argument('--report', action='store_true', help='Generate HTML report with plots')

  args = parser.parse_args()

  if '/' in args.route or '|' in args.route:
    lr = LogReader(args.route)
  else:
    segs = sorted([seg for seg in os.listdir(Paths.log_root()) if args.route in seg])
    lr = LogReader([os.path.join(Paths.log_root(), seg, 'rlog.zst') for seg in segs])

  CP = lr.first('carParams')
  ID = lr.first('initData')
  platform = CP.carFingerprint
  print(f'Scoring route for {platform}')

  signals = extract_lateral_signals(lr)
  results = score_route(signals)

  if results is None:
    print('Not enough active lateral control data to score (need at least 10 frames)')
  else:
    print_results(results, platform)
    if args.report:
      generate_report(signals, results, platform, args.route, CP, ID)
