import numpy as np
import pandas as pd

from src.setbCorruption import (
  CorruptionParams,
  apply_setb_corruption,
  apply_setb_corruption_with_record,
)


def _sample_df():
  return pd.DataFrame({
    "player_id": list(range(8)),
    "team": ["offense"] * 4 + ["defense"] * 4,
    "is_offense": [True] * 4 + [False] * 4,
    "position": ["OL", "OL", "WR", "RB", "DL", "LB", "CB", "S"],
    "x_yards": [-1.0, -1.0, 0.0, -4.5, 1.0, 4.5, 14.0, 15.0],
    "y_yards": [-2.0, 2.0, -12.0, 0.0, -1.0, 2.5, 18.0, -6.0],
  })


def test_disabled_returns_exact_clean_copy():
  df = _sample_df()
  params = CorruptionParams(
    enabled=False,
    shift_x_yards=3.0,
    scale_x=1.5,
    off_by_five_prob=1.0,
    noise_std_yards=2.0,
    dropout_prob=0.9,
    team_flip_prob=1.0,
  )
  out = apply_setb_corruption(df, params, seed=42)
  pd.testing.assert_frame_equal(out, df)
  # Ensure copy, not same object
  out.iloc[0, out.columns.get_loc("x_yards")] = 999.0
  assert df.iloc[0]["x_yards"] == -1.0

  arr = np.array([[1.0, 2.0], [3.0, 4.0]])
  arr_out = apply_setb_corruption(arr, params, seed=42)
  assert np.array_equal(arr_out, arr)
  arr_out[0, 0] = -999.0
  assert arr[0, 0] == 1.0

  pair = (arr.copy(), arr.copy() + 10.0)
  o_out, d_out = apply_setb_corruption(pair, params, seed=42)
  assert np.array_equal(o_out, pair[0])
  assert np.array_equal(d_out, pair[1])


def test_determinism_same_seed():
  df = _sample_df()
  params = CorruptionParams(
    enabled=True,
    shift_x_yards=0.5,
    shift_y_yards=-0.25,
    scale_x=1.05,
    scale_y=0.95,
    off_by_five_prob=0.5,
    noise_std_yards=0.8,
    dropout_prob=0.1,
    team_flip_prob=0.25,
  )
  out1, rec1 = apply_setb_corruption_with_record(df, params, seed=123)
  out2, rec2 = apply_setb_corruption_with_record(df, params, seed=123)
  pd.testing.assert_frame_equal(out1, out2)
  assert rec1 == rec2


def test_shift_and_scale_exact():
  df = _sample_df()
  params = CorruptionParams(
    enabled=True,
    shift_x_yards=2.0,
    shift_y_yards=-3.0,
    scale_x=1.5,
    scale_y=0.5,
  )
  out = apply_setb_corruption(df, params, seed=42)
  assert np.allclose(out["x_yards"].to_numpy(), df["x_yards"].to_numpy() * 1.5 + 2.0)
  assert np.allclose(out["y_yards"].to_numpy(), df["y_yards"].to_numpy() * 0.5 - 3.0)


def test_off_by_five_shifts_all_players_together():
  df = _sample_df()
  params = CorruptionParams(enabled=True, off_by_five_prob=1.0)
  out, rec = apply_setb_corruption_with_record(df, params, seed=7)
  delta = out["x_yards"].to_numpy() - df["x_yards"].to_numpy()
  assert rec["applied_off_by_five_yards"] in (-5.0, 5.0)
  assert np.allclose(delta, rec["applied_off_by_five_yards"])
  assert np.allclose(out["y_yards"].to_numpy(), df["y_yards"].to_numpy())


def test_noise_perturbs_positions():
  coords = np.zeros((200, 2), dtype=np.float64)
  params = CorruptionParams(enabled=True, noise_std_yards=1.5)
  out = apply_setb_corruption(coords, params, seed=99)
  assert out.shape == coords.shape
  std_est = float(np.std(out))
  assert 1.2 < std_est < 1.8


def test_dropout_by_depth_and_position_and_min_players():
  df = _sample_df()
  # Drop all far players (>= 12 yds) and all WR players
  params = CorruptionParams(
    enabled=True,
    dropout_far_depth_yards=12.0,
    dropout_far_prob=1.0,
    dropout_by_position={"WR": 1.0},
  )
  out, rec = apply_setb_corruption_with_record(df, params, seed=42)
  assert "CB" not in out["position"].values
  assert "S" not in out["position"].values
  assert "WR" not in out["position"].values
  assert rec["dropped_count"] == 3

  # min_players_per_team preserves minimum count per side
  params_floor = CorruptionParams(
    enabled=True,
    dropout_prob=1.0,
    min_players_per_team=2,
  )
  out_floor = apply_setb_corruption(df, params_floor, seed=42)
  assert int(np.sum(out_floor["is_offense"])) == 2
  assert int(np.sum(~out_floor["is_offense"])) == 2


def test_team_flip_recorded_dataframe_and_pair():
  df = _sample_df()
  params = CorruptionParams(enabled=True, team_flip_prob=1.0)
  out, rec = apply_setb_corruption_with_record(df, params, seed=42)
  assert rec["team_flipped_count"] == len(df)
  assert bool(out["team_flipped"].all())
  assert np.array_equal(out["is_offense"].to_numpy(), ~df["is_offense"].to_numpy())
  assert np.all(out["team"].to_numpy() != df["team"].to_numpy())
  assert out.attrs["corruption_record"]["team_flipped_count"] == len(df)

  off_c = np.array([[-1.0, 0.0], [-2.0, 1.0]])
  def_c = np.array([[5.0, 2.0]])
  (o_out, d_out), pair_rec = apply_setb_corruption_with_record((off_c, def_c), params, seed=42)
  assert pair_rec["team_flipped_count"] == 3
  assert np.array_equal(o_out, def_c)
  assert np.array_equal(d_out, off_c)
