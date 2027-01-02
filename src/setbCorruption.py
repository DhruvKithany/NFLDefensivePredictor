"""Deterministic synthetic corruption injector for Set B robustness stress testing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CorruptionParams:
  """Parameters controlling deterministic coordinate and label corruptions."""

  enabled: bool = False
  shift_x_yards: float = 0.0
  shift_y_yards: float = 0.0
  scale_x: float = 1.0
  scale_y: float = 1.0
  off_by_five_prob: float = 0.0
  noise_std_yards: float = 0.0
  dropout_prob: float = 0.0
  dropout_far_depth_yards: float = 12.0
  dropout_far_prob: float = 0.0
  dropout_by_position: dict[str, float] = field(default_factory=dict)
  team_flip_prob: float = 0.0
  min_players_per_team: int = 0

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


def _sample_off_by_five_shift(rng: np.random.Generator, prob: float) -> float:
  if prob <= 0.0:
    return 0.0
  if float(rng.random()) < float(prob):
    return -5.0 if float(rng.random()) < 0.5 else 5.0
  return 0.0


def _transform_coords(
  coords: np.ndarray,
  params: CorruptionParams,
  rng: np.random.Generator,
  off_by_five_shift: float,
) -> np.ndarray:
  arr = np.asarray(coords, dtype=np.float64).copy()
  if arr.size == 0:
    return arr.reshape(0, 2)
  arr[:, 0] = arr[:, 0] * float(params.scale_x) + float(params.shift_x_yards) + off_by_five_shift
  arr[:, 1] = arr[:, 1] * float(params.scale_y) + float(params.shift_y_yards)
  if params.noise_std_yards > 0.0:
    arr = arr + rng.normal(0.0, float(params.noise_std_yards), size=arr.shape)
  return arr


def _compute_keep_mask(
  x_vals: np.ndarray,
  positions: list[str] | None,
  params: CorruptionParams,
  rng: np.random.Generator,
  min_keep: int = 0,
) -> np.ndarray:
  n = len(x_vals)
  if n == 0:
    return np.zeros(0, dtype=bool)
  keep = np.ones(n, dtype=bool)
  for i in range(n):
    drop_p = float(params.dropout_prob)
    if abs(float(x_vals[i])) >= float(params.dropout_far_depth_yards):
      drop_p = max(drop_p, float(params.dropout_far_prob))
    if positions is not None and params.dropout_by_position:
      pos = positions[i]
      if pos in params.dropout_by_position:
        drop_p = max(drop_p, float(params.dropout_by_position[pos]))
    drop_p = max(0.0, min(1.0, drop_p))
    if drop_p > 0.0 and float(rng.random()) < drop_p:
      keep[i] = False

  if min_keep > 0 and int(np.sum(keep)) < min(min_keep, n):
    dropped_idx = np.where(~keep)[0]
    need = min(min_keep, n) - int(np.sum(keep))
    restore = rng.choice(dropped_idx, size=need, replace=False)
    keep[restore] = True
  return keep


def _detect_coord_cols(df: pd.DataFrame) -> tuple[str, str]:
  for xc, yc in (("x_yards", "y_yards"), ("x", "y"), ("relX", "relY")):
    if xc in df.columns and yc in df.columns:
      return xc, yc
  raise ValueError(
    "DataFrame must contain coordinate columns ('x_yards','y_yards'), ('x','y'), or ('relX','relY')."
  )


def _apply_dataframe_corruption(
  df: pd.DataFrame,
  params: CorruptionParams,
  rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, Any]]:
  if not params.enabled:
    clean = df.copy(deep=True)
    record = {
      "enabled": False,
      "applied_off_by_five_yards": 0.0,
      "dropped_count": 0,
      "team_flipped_count": 0,
      "team_flipped_indices": [],
    }
    return clean, record

  out = df.copy(deep=True)
  x_col, y_col = _detect_coord_cols(out)
  off_by_five = _sample_off_by_five_shift(rng, params.off_by_five_prob)

  coords = out[[x_col, y_col]].to_numpy(dtype=np.float64)
  corrupted = _transform_coords(coords, params, rng, off_by_five)
  out[x_col] = corrupted[:, 0]
  out[y_col] = corrupted[:, 1]

  positions: list[str] | None = None
  for p_col in ("position", "pos"):
    if p_col in out.columns:
      positions = out[p_col].astype(str).tolist()
      break

  orig_len = len(out)
  # Respect min_players_per_team per side if team indicator exists, otherwise overall
  if params.min_players_per_team > 0 and "is_offense" in out.columns:
    keep = np.ones(orig_len, dtype=bool)
    is_off = out["is_offense"].to_numpy(dtype=bool)
    for mask in (is_off, ~is_off):
      idxs = np.where(mask)[0]
      if len(idxs) > 0:
        sub_pos = [positions[i] for i in idxs] if positions is not None else None
        keep[idxs] = _compute_keep_mask(
          corrupted[idxs, 0], sub_pos, params, rng, min_keep=params.min_players_per_team
        )
  else:
    keep = _compute_keep_mask(
      corrupted[:, 0], positions, params, rng, min_keep=params.min_players_per_team
    )

  out = out.loc[keep].copy()
  dropped_count = orig_len - len(out)

  # Team-flip recording
  n_rem = len(out)
  flip_prob = max(0.0, min(1.0, float(params.team_flip_prob)))
  flip_mask = (rng.random(n_rem) < flip_prob) if (flip_prob > 0.0 and n_rem > 0) else np.zeros(n_rem, dtype=bool)
  flipped_indices = out.index[flip_mask].tolist()

  out["team_flipped"] = flip_mask
  if np.any(flip_mask):
    for bool_col in ("is_offense", "isOff"):
      if bool_col in out.columns:
        out.loc[flip_mask, bool_col] = ~out.loc[flip_mask, bool_col].astype(bool)
    if "team" in out.columns:
      uniq = [v for v in out["team"].dropna().unique().tolist() if str(v).lower() != "football"]
      if len(uniq) == 2:
        swap_map = {uniq[0]: uniq[1], uniq[1]: uniq[0]}
        out.loc[flip_mask, "team"] = out.loc[flip_mask, "team"].map(lambda v: swap_map.get(v, v))
      else:
        def _swap_side(v: Any) -> Any:
          s = str(v).lower()
          if s == "offense":
            return "defense"
          if s == "defense":
            return "offense"
          return v
        out.loc[flip_mask, "team"] = out.loc[flip_mask, "team"].map(_swap_side)
    if "side" in out.columns:
      def _swap_side_val(v: Any) -> Any:
        s = str(v).lower()
        if s == "offense":
          return "defense"
        if s == "defense":
          return "offense"
        return v
      out.loc[flip_mask, "side"] = out.loc[flip_mask, "side"].map(_swap_side_val)
    if "club" in out.columns:
      clubs = [c for c in out["club"].dropna().unique().tolist() if str(c).lower() != "football"]
      if len(clubs) == 2:
        club_map = {clubs[0]: clubs[1], clubs[1]: clubs[0]}
        out.loc[flip_mask, "club"] = out.loc[flip_mask, "club"].map(lambda c: club_map.get(c, c))

  record = {
    "enabled": True,
    "applied_off_by_five_yards": float(off_by_five),
    "dropped_count": int(dropped_count),
    "team_flipped_count": int(np.sum(flip_mask)),
    "team_flipped_indices": flipped_indices,
  }
  out.attrs["corruption_record"] = record
  return out, record


def _apply_pair_corruption(
  off_coords: np.ndarray,
  def_coords: np.ndarray,
  params: CorruptionParams,
  rng: np.random.Generator,
) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
  o_in = np.asarray(off_coords, dtype=np.float64)
  d_in = np.asarray(def_coords, dtype=np.float64)
  if o_in.size == 0:
    o_in = o_in.reshape(0, 2)
  if d_in.size == 0:
    d_in = d_in.reshape(0, 2)

  if not params.enabled:
    record = {
      "enabled": False,
      "applied_off_by_five_yards": 0.0,
      "dropped_count": 0,
      "team_flipped_count": 0,
      "team_flipped_indices": [],
    }
    return (o_in.copy(), d_in.copy()), record

  off_by_five = _sample_off_by_five_shift(rng, params.off_by_five_prob)
  o_cor = _transform_coords(o_in, params, rng, off_by_five)
  d_cor = _transform_coords(d_in, params, rng, off_by_five)

  o_keep = _compute_keep_mask(o_cor[:, 0], None, params, rng, min_keep=params.min_players_per_team)
  d_keep = _compute_keep_mask(d_cor[:, 0], None, params, rng, min_keep=params.min_players_per_team)
  dropped_count = int(len(o_cor) - np.sum(o_keep)) + int(len(d_cor) - np.sum(d_keep))

  o_cor = o_cor[o_keep]
  d_cor = d_cor[d_keep]

  flip_prob = max(0.0, min(1.0, float(params.team_flip_prob)))
  o_flip = (rng.random(len(o_cor)) < flip_prob) if (flip_prob > 0.0 and len(o_cor) > 0) else np.zeros(len(o_cor), dtype=bool)
  d_flip = (rng.random(len(d_cor)) < flip_prob) if (flip_prob > 0.0 and len(d_cor) > 0) else np.zeros(len(d_cor), dtype=bool)

  o_final_parts = [o_cor[~o_flip]]
  d_final_parts = [d_cor[~d_flip]]
  if np.any(d_flip):
    o_final_parts.append(d_cor[d_flip])
  if np.any(o_flip):
    d_final_parts.append(o_cor[o_flip])

  o_final = np.vstack(o_final_parts) if sum(len(p) for p in o_final_parts) > 0 else np.zeros((0, 2), dtype=np.float64)
  d_final = np.vstack(d_final_parts) if sum(len(p) for p in d_final_parts) > 0 else np.zeros((0, 2), dtype=np.float64)

  flipped_indices = (
    [f"off_{int(i)}" for i in np.where(o_flip)[0]]
    + [f"def_{int(i)}" for i in np.where(d_flip)[0]]
  )
  record = {
    "enabled": True,
    "applied_off_by_five_yards": float(off_by_five),
    "dropped_count": int(dropped_count),
    "team_flipped_count": int(len(flipped_indices)),
    "team_flipped_indices": flipped_indices,
  }
  return (o_final, d_final), record


def apply_setb_corruption_with_record(
  df_or_coords: pd.DataFrame | np.ndarray | tuple[np.ndarray, np.ndarray],
  params: CorruptionParams,
  seed: int = 42,
) -> tuple[pd.DataFrame | np.ndarray | tuple[np.ndarray, np.ndarray], dict[str, Any]]:
  """Apply deterministic Set B corruptions and return both corrupted data and audit record."""
  rng = np.random.default_rng(seed)

  if isinstance(df_or_coords, pd.DataFrame):
    return _apply_dataframe_corruption(df_or_coords, params, rng)

  if isinstance(df_or_coords, tuple) and len(df_or_coords) == 2:
    return _apply_pair_corruption(df_or_coords[0], df_or_coords[1], params, rng)

  arr = np.asarray(df_or_coords, dtype=np.float64)
  if arr.size == 0:
    arr = arr.reshape(0, 2)
  if arr.ndim != 2 or arr.shape[1] != 2:
    raise ValueError(f"Expected Nx2 coordinate array, got shape {arr.shape}")

  if not params.enabled:
    record = {
      "enabled": False,
      "applied_off_by_five_yards": 0.0,
      "dropped_count": 0,
      "team_flipped_count": 0,
      "team_flipped_indices": [],
    }
    return arr.copy(), record

  off_by_five = _sample_off_by_five_shift(rng, params.off_by_five_prob)
  corrupted = _transform_coords(arr, params, rng, off_by_five)
  keep = _compute_keep_mask(corrupted[:, 0], None, params, rng, min_keep=params.min_players_per_team)
  dropped_count = int(len(corrupted) - np.sum(keep))
  corrupted = corrupted[keep]
  record = {
    "enabled": True,
    "applied_off_by_five_yards": float(off_by_five),
    "dropped_count": dropped_count,
    "team_flipped_count": 0,
    "team_flipped_indices": [],
  }
  return corrupted, record


def apply_setb_corruption(
  df_or_coords: pd.DataFrame | np.ndarray | tuple[np.ndarray, np.ndarray],
  params: CorruptionParams,
  seed: int = 42,
) -> pd.DataFrame | np.ndarray | tuple[np.ndarray, np.ndarray]:
  """Apply deterministic Set B corruptions.

  When `params.enabled` is False, returns an exact clean copy unchanged.
  For DataFrame inputs when enabled, flip and shift metadata are also stored
  in `result.attrs["corruption_record"]` and per-row `team_flipped`.
  """
  result, _ = apply_setb_corruption_with_record(df_or_coords, params, seed=seed)
  return result
