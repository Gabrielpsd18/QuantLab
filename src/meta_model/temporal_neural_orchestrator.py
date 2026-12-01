"""Temporal Neural Orchestrator with causal multi-horizon memory and walk-forward capital allocation.

Implements a chronological, zero-leakage portfolio orchestrator that:
1. Describes each decision instant using causally closed features across all 5 horizons
   (1h, 4h, 1d, 3d, 7d) plus cross-asset market context.
2. Retrieves similar historical closed scenarios from a causal memory (exit_date <= t)
   and summarizes similarity, effective sample size, and historical hit-rate/returns.
3. Uses a set-attention PyTorch neural network to score concurrent (symbol, style,
   technique, direction) candidates together with portfolio/capital state, learning
   weights over similarity, historical accuracy, style, technique, and capital.
4. Outputs per-candidate capital allocations plus a learned abstention (cash) weight,
   allowing multiple distinct style/technique combinations per symbol subject to total
   capital and per-symbol risk limits.
5. Trains and evaluates via chronological walk-forward windows (up to 2 years of closed
   trades per training window, evaluated strictly out-of-sample on subsequent periods).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn

STYLES: Tuple[str, ...] = (
    "tactical",
    "swing_short",
    "swing_positional",
    "swing_3d",
    "swing_7d",
)

STYLE_TO_TF: Dict[str, str] = {
    "tactical": "1h",
    "swing_short": "4h",
    "swing_positional": "1d",
    "swing_3d": "3d",
    "swing_7d": "1w",
}

HORIZON_TFS: Tuple[str, ...] = ("1h", "4h", "1d", "3d", "1w")

TF_DELTAS: Dict[str, pd.Timedelta] = {
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
    "3d": pd.Timedelta(days=3),
    "1w": pd.Timedelta(days=7),
}

EXPERTS: Tuple[str, ...] = (
    "TrendExpert",
    "ReversalExpert",
    "BreakoutExpert",
    "VolatilityExpert",
    "MomentumExpert",
)

HORIZON_FEATURES: Tuple[str, ...] = (
    "rsi_14",
    "adx_14",
    "atr_relative",
    "roc_5",
    "volume_relative_20",
    "dist_to_sma_50",
)

ANALOG_FEATURE_NAMES: Tuple[str, ...] = (
    "analog_sim_max",
    "analog_sim_mean",
    "analog_eff_n",
    "analog_win_rate",
    "analog_mean_r",
    "analog_std_r",
    "combo_sim_max",
    "combo_eff_n",
    "combo_win_rate",
    "combo_mean_r",
    "combo_std_r",
    "combo_dir_win_rate",
)

PORTFOLIO_CONTEXT_NAMES: Tuple[str, ...] = (
    "available_cash_ratio",
    "total_exposure_ratio",
    "open_positions_ratio",
    "symbol_exposure_ratio",
    "same_symbol_candidate_frac",
)


def _to_utc_ns(series_or_ts) -> np.ndarray | int:
    if isinstance(series_or_ts, (pd.Timestamp, str)):
        return int(pd.Timestamp(series_or_ts).tz_convert("UTC").value
                   if pd.Timestamp(series_or_ts).tzinfo is not None
                   else pd.Timestamp(series_or_ts, tz="UTC").value)
    dt = pd.to_datetime(series_or_ts, utc=True, errors="raise")
    if isinstance(dt, pd.Series):
        dt = dt.dt.as_unit("ns")
    else:
        dt = dt.as_unit("ns")
    return dt.astype("int64").to_numpy()


class MultiHorizonStateBuilder:
    """Builds strictly causal multi-horizon + cross-asset state vectors at any timestamp t.

    For each horizon tf in (1h, 4h, 1d, 3d, 1w), a candle with open `date` is only
    observable at decision time `t` if `date + TF_DELTAS[tf] <= t`.
    """

    def __init__(
        self,
        features_by_tf: Dict[str, pd.DataFrame],
        feature_cols: Sequence[str] = HORIZON_FEATURES,
        horizons: Sequence[str] = HORIZON_TFS,
    ):
        self.feature_cols = tuple(feature_cols)
        self.horizons = tuple(horizons)
        self.n_feat = len(self.feature_cols)
        self.state_dim = len(self.horizons) * self.n_feat + 2 * self.n_feat

        # Index per (tf, symbol): (avail_ns_sorted, values_float32)
        self._symbol_index: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
        # Cross-asset market summary on finest available horizon (prefer 1h, fallback first)
        self._market_avail_ns: np.ndarray = np.empty(0, dtype=np.int64)
        self._market_stats: np.ndarray = np.empty((0, 2 * self.n_feat), dtype=np.float32)

        market_frames = []
        for tf in self.horizons:
            df = features_by_tf.get(tf)
            if df is None or df.empty:
                continue
            work = df[["date", "symbol", *self.feature_cols]].copy()
            work["date"] = pd.to_datetime(
                work["date"], utc=True, errors="raise"
            ).dt.as_unit("ns")
            work["avail_ns"] = (work["date"] + TF_DELTAS[tf]).astype("int64")
            work = work.sort_values(["symbol", "avail_ns"], kind="mergesort")
            for sym, grp in work.groupby("symbol", sort=False):
                vals = grp.loc[:, self.feature_cols].to_numpy(dtype=np.float32)
                vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
                self._symbol_index[(tf, str(sym))] = (
                    grp["avail_ns"].to_numpy(dtype=np.int64),
                    vals,
                )
            if tf == "1h" or not market_frames:
                market_frames.append((tf, work))

        if market_frames:
            # Prefer 1h for cross-asset market context if present
            chosen_tf, mdf = next(
                ((tf, f) for tf, f in market_frames if tf == "1h"),
                market_frames[0],
            )
            grouped = mdf.groupby("avail_ns", sort=True)[list(self.feature_cols)]
            mean_df = grouped.mean().fillna(0.0)
            std_df = grouped.std(ddof=0).fillna(0.0)
            self._market_avail_ns = mean_df.index.to_numpy(dtype=np.int64)
            self._market_stats = np.concatenate(
                [
                    mean_df.to_numpy(dtype=np.float32),
                    std_df.to_numpy(dtype=np.float32),
                ],
                axis=1,
            )

    def build_for_queries(
        self,
        symbols: Sequence[str],
        decision_dates: Sequence[pd.Timestamp] | pd.Series,
    ) -> np.ndarray:
        """Vectorized causal lookup of multi-horizon + cross-asset state for N queries."""
        n = len(symbols)
        out = np.zeros((n, self.state_dim), dtype=np.float32)
        if n == 0:
            return out

        t_ns = _to_utc_ns(decision_dates)
        sym_arr = np.asarray(symbols, dtype=object)

        # Group query indices by symbol for fast vectorized searchsorted
        unique_syms, inverse = np.unique(sym_arr, return_inverse=True)
        for sym_idx, sym in enumerate(unique_syms):
            q_mask = np.flatnonzero(inverse == sym_idx)
            q_times = t_ns[q_mask]
            for h_idx, tf in enumerate(self.horizons):
                entry = self._symbol_index.get((tf, str(sym)))
                if entry is None:
                    continue
                avail_ns, vals = entry
                pos = np.searchsorted(avail_ns, q_times, side="right") - 1
                valid = pos >= 0
                if valid.any():
                    col_start = h_idx * self.n_feat
                    out[q_mask[valid], col_start : col_start + self.n_feat] = vals[pos[valid]]

        if len(self._market_avail_ns) > 0:
            m_pos = np.searchsorted(self._market_avail_ns, t_ns, side="right") - 1
            m_valid = m_pos >= 0
            if m_valid.any():
                m_start = len(self.horizons) * self.n_feat
                out[m_valid, m_start:] = self._market_stats[m_pos[m_valid]]

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class CausalScenarioMemory:
    """Stores closed historical episodes and retrieves causal similarity-weighted analogs.

    Only episodes with `exit_date <= t` are ever visible when querying at time `t`.
    """

    def __init__(
        self,
        state_dim: int,
        top_k: int = 32,
        combo_top_k: int = 16,
        max_capacity: int = 20_000,
        sim_temperature: float = 4.0,
    ):
        self.state_dim = state_dim
        self.top_k = top_k
        self.combo_top_k = combo_top_k
        self.max_capacity = max_capacity
        self.sim_temperature = sim_temperature

        self.mean = np.zeros(state_dim, dtype=np.float32)
        self.std = np.ones(state_dim, dtype=np.float32)
        self._fitted_scaler = False

        self._norm_vectors = np.empty((0, state_dim), dtype=np.float32)
        self._style_ids = np.empty(0, dtype=np.int32)
        self._expert_ids = np.empty(0, dtype=np.int32)
        self._signs = np.empty(0, dtype=np.float32)
        self._exit_ns = np.empty(0, dtype=np.int64)
        self._wins = np.empty(0, dtype=np.float32)
        self._net_r = np.empty(0, dtype=np.float32)

    def fit_scaler(self, raw_states: np.ndarray) -> None:
        """Fits standardization strictly on training-window states."""
        if len(raw_states) == 0:
            return
        self.mean = np.mean(raw_states, axis=0).astype(np.float32)
        std = np.std(raw_states, axis=0).astype(np.float32)
        self.std = np.where(std > 1e-5, std, 1.0).astype(np.float32)
        self._fitted_scaler = True

    def transform(self, raw_states: np.ndarray) -> np.ndarray:
        if not self._fitted_scaler:
            normed = raw_states.astype(np.float32)
        else:
            normed = ((raw_states - self.mean) / self.std).astype(np.float32)
        normed = np.clip(normed, -8.0, 8.0)
        norms = np.linalg.norm(normed, axis=1, keepdims=True)
        norms = np.where(norms > 1e-6, norms, 1.0)
        return normed / norms

    def clear(self) -> None:
        self._norm_vectors = np.empty((0, self.state_dim), dtype=np.float32)
        self._style_ids = np.empty(0, dtype=np.int32)
        self._expert_ids = np.empty(0, dtype=np.int32)
        self._signs = np.empty(0, dtype=np.float32)
        self._exit_ns = np.empty(0, dtype=np.int64)
        self._wins = np.empty(0, dtype=np.float32)
        self._net_r = np.empty(0, dtype=np.float32)

    def add_episodes(
        self,
        raw_states: np.ndarray,
        style_ids: np.ndarray,
        expert_ids: np.ndarray,
        signs: np.ndarray,
        exit_ns: np.ndarray,
        wins: np.ndarray,
        net_r: np.ndarray,
    ) -> None:
        if len(raw_states) == 0:
            return
        vecs = self.transform(raw_states)
        self._norm_vectors = np.concatenate([self._norm_vectors, vecs], axis=0)
        self._style_ids = np.concatenate([self._style_ids, np.asarray(style_ids, dtype=np.int32)])
        self._expert_ids = np.concatenate([self._expert_ids, np.asarray(expert_ids, dtype=np.int32)])
        self._signs = np.concatenate([self._signs, np.asarray(signs, dtype=np.float32)])
        self._exit_ns = np.concatenate([self._exit_ns, np.asarray(exit_ns, dtype=np.int64)])
        self._wins = np.concatenate([self._wins, np.asarray(wins, dtype=np.float32)])
        self._net_r = np.concatenate([self._net_r, np.asarray(net_r, dtype=np.float32)])

        if len(self._exit_ns) > self.max_capacity:
            # Keep most recent closed episodes
            keep = np.argsort(self._exit_ns)[-self.max_capacity :]
            self._norm_vectors = self._norm_vectors[keep]
            self._style_ids = self._style_ids[keep]
            self._expert_ids = self._expert_ids[keep]
            self._signs = self._signs[keep]
            self._exit_ns = self._exit_ns[keep]
            self._wins = self._wins[keep]
            self._net_r = self._net_r[keep]

    def __len__(self) -> int:
        return len(self._exit_ns)

    def _summarize_subset(
        self,
        sims: np.ndarray,
        wins: np.ndarray,
        net_r: np.ndarray,
        k: int,
    ) -> Tuple[float, float, float, float, float, float]:
        if len(sims) == 0:
            return 0.0, 0.0, 0.0, 0.5, 0.0, 1.0
        if len(sims) > k:
            idx = np.argpartition(sims, -k)[-k:]
            sims = sims[idx]
            wins = wins[idx]
            net_r = net_r[idx]

        sim_max = float(np.max(sims))
        sim_mean = float(np.mean(np.maximum(sims, 0.0)))
        # Exponential similarity kernel weights
        w = np.exp(self.sim_temperature * np.clip(sims - 1.0, -4.0, 0.0))
        w = np.where(sims > 0.0, w, 1e-6)
        w_sum = float(np.sum(w))
        w_sq_sum = float(np.sum(w * w))
        eff_n = (w_sum * w_sum) / max(w_sq_sum, 1e-12)
        eff_n_norm = float(np.log1p(eff_n) / np.log1p(max(k, 1)))

        if w_sum <= 1e-12:
            return sim_max, sim_mean, 0.0, 0.5, 0.0, 1.0

        p_w = w / w_sum
        # Bayesian shrinkage toward neutral prior (0.5 win, 0.0 R) when eff_n is tiny
        prior_strength = 2.0
        win_rate = float((np.sum(w * wins) + prior_strength * 0.5) / (w_sum + prior_strength))
        mean_r = float(np.sum(w * net_r) / (w_sum + prior_strength))
        var_r = float(np.sum(p_w * np.square(net_r - mean_r)))
        std_r = float(np.sqrt(max(var_r, 0.0)))
        return sim_max, sim_mean, eff_n_norm, win_rate, mean_r, std_r

    def query_batch(
        self,
        raw_states: np.ndarray,
        style_ids: np.ndarray,
        expert_ids: np.ndarray,
        signs: np.ndarray,
        query_ns: int,
    ) -> np.ndarray:
        """Returns (M, 12) causal analog evidence features using only exit_ns <= query_ns."""
        m = len(raw_states)
        out = np.zeros((m, len(ANALOG_FEATURE_NAMES)), dtype=np.float32)
        # Default neutral priors
        out[:, 3] = 0.5
        out[:, 5] = 1.0
        out[:, 8] = 0.5
        out[:, 10] = 1.0
        out[:, 11] = 0.5

        if m == 0 or len(self._exit_ns) == 0:
            return out

        q_vecs = self.transform(raw_states)
        if int(np.max(self._exit_ns)) <= query_ns:
            mem_vecs = self._norm_vectors
            mem_styles = self._style_ids
            mem_experts = self._expert_ids
            mem_signs = self._signs
            mem_wins = self._wins
            mem_r = self._net_r
        else:
            causal_idx = np.flatnonzero(self._exit_ns <= query_ns)
            if len(causal_idx) == 0:
                return out
            mem_vecs = self._norm_vectors[causal_idx]
            mem_styles = self._style_ids[causal_idx]
            mem_experts = self._expert_ids[causal_idx]
            mem_signs = self._signs[causal_idx]
            mem_wins = self._wins[causal_idx]
            mem_r = self._net_r[causal_idx]

        # Cosine similarity matrix: (M, N_causal)
        sim_matrix = q_vecs @ mem_vecs.T

        for i in range(m):
            sims = sim_matrix[i]
            s_max, s_mean, eff_n, w_rate, m_r, std_r = self._summarize_subset(
                sims, mem_wins, mem_r, self.top_k
            )
            out[i, 0] = s_max
            out[i, 1] = s_mean
            out[i, 2] = eff_n
            out[i, 3] = w_rate
            out[i, 4] = m_r
            out[i, 5] = std_r

            combo_mask = (mem_styles == style_ids[i]) & (mem_experts == expert_ids[i])
            if combo_mask.any():
                c_max, _, c_eff, c_wr, c_mr, c_sr = self._summarize_subset(
                    sims[combo_mask],
                    mem_wins[combo_mask],
                    mem_r[combo_mask],
                    self.combo_top_k,
                )
                out[i, 6] = c_max
                out[i, 7] = c_eff
                out[i, 8] = c_wr
                out[i, 9] = c_mr
                out[i, 10] = c_sr

            dir_mask = combo_mask & (mem_signs == signs[i])
            if dir_mask.any():
                _, _, _, d_wr, _, _ = self._summarize_subset(
                    sims[dir_mask],
                    mem_wins[dir_mask],
                    mem_r[dir_mask],
                    self.combo_top_k,
                )
                out[i, 11] = d_wr

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class TemporalNeuralOrchestratorNet(nn.Module):
    """Set-Attention Neural Orchestrator with learned abstention (cash) logit.

    Processes a variable-sized set of concurrent candidates at timestamp `t`,
    jointly considering multi-horizon state, historical analog reliability,
    style/technique identity, and portfolio capital constraints.
    """

    def __init__(self, candidate_dim: int, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.candidate_dim = candidate_dim
        self.d_model = d_model

        self.encoder = nn.Sequential(
            nn.Linear(candidate_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.alloc_head = nn.Linear(d_model, 1)
        self.win_head = nn.Linear(d_model, 1)
        self.ret_head = nn.Linear(d_model, 1)

        # Learned cash / abstention head conditioned on pooled candidates + evidence quality
        # Pool: mean(d_model) + max(d_model) + [max_sim, max_eff_n, cash_ratio, exposure_ratio]
        self.cash_head = nn.Sequential(
            nn.Linear(d_model * 2 + 4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        cand_features: torch.Tensor,
        analog_summary: torch.Tensor,
        portfolio_summary: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            cand_features: (B, M, D_cand)
            analog_summary: (B, M, 2) containing [analog_sim_max, analog_eff_n]
            portfolio_summary: (B, 2) containing [available_cash_ratio, total_exposure_ratio]
            padding_mask: (B, M) bool tensor where True = padded (ignored)

        Returns:
            alloc_weights: (B, M) capital allocation weights summing with cash_weight to 1
            cash_weight: (B, 1) learned abstention weight
            win_logits: (B, M) auxiliary win probability logits
            pred_r: (B, M) auxiliary expected net_R
        """
        hidden = self.encoder(cand_features)
        attn_out = self.attn_layer(hidden, src_key_padding_mask=padding_mask)

        cand_logits = self.alloc_head(attn_out).squeeze(-1)
        win_logits = self.win_head(attn_out).squeeze(-1)
        pred_r = self.ret_head(attn_out).squeeze(-1)

        if padding_mask is not None:
            valid = (~padding_mask).unsqueeze(-1).float()
            denom = valid.sum(dim=1).clamp(min=1.0)
            mean_pool = (attn_out * valid).sum(dim=1) / denom
            masked_attn = attn_out.masked_fill(padding_mask.unsqueeze(-1), -1e9)
            max_pool = masked_attn.max(dim=1).values
            masked_analog = analog_summary.masked_fill(padding_mask.unsqueeze(-1), 0.0)
            max_sim = masked_analog[:, :, 0].max(dim=1, keepdim=True).values
            max_eff = masked_analog[:, :, 1].max(dim=1, keepdim=True).values
            cand_logits = cand_logits.masked_fill(padding_mask, -1e9)
        else:
            mean_pool = attn_out.mean(dim=1)
            max_pool = attn_out.max(dim=1).values
            max_sim = analog_summary[:, :, 0].max(dim=1, keepdim=True).values
            max_eff = analog_summary[:, :, 1].max(dim=1, keepdim=True).values

        cash_in = torch.cat(
            [mean_pool, max_pool, max_sim, max_eff, portfolio_summary], dim=-1
        )
        cash_logit = self.cash_head(cash_in)  # (B, 1)

        all_logits = torch.cat([cand_logits, cash_logit], dim=-1)
        all_probs = torch.softmax(all_logits, dim=-1)
        alloc_weights = all_probs[:, :-1]
        cash_weight = all_probs[:, -1:]
        return alloc_weights, cash_weight, win_logits, pred_r


@dataclass
class WalkForwardConfig:
    initial_capital: float = 10_000.0
    train_window_days: int = 730
    eval_step_days: int = 90
    min_train_episodes: int = 200
    max_total_exposure: float = 1.0
    max_symbol_exposure: float = 0.35
    min_allocation_pct: float = 0.015
    risk_aversion: float = 0.5
    epochs_per_window: int = 18
    lr: float = 1e-3
    seed: int = 42
    top_k_analogs: int = 32
    combo_top_k_analogs: int = 16
    max_memory_capacity: int = 4_096
    max_train_steps_per_window: int = 2_000
    verbose: bool = False


def _encode_candidate_matrix(
    norm_states: np.ndarray,
    analog_feats: np.ndarray,
    style_ids: np.ndarray,
    expert_ids: np.ndarray,
    signs: np.ndarray,
    atr_rel: np.ndarray,
    portfolio_ctx: np.ndarray,
    n_styles: int,
    n_experts: int,
) -> np.ndarray:
    m = len(norm_states)
    style_oh = np.zeros((m, n_styles), dtype=np.float32)
    style_oh[np.arange(m), style_ids] = 1.0
    expert_oh = np.zeros((m, n_experts), dtype=np.float32)
    expert_oh[np.arange(m), expert_ids] = 1.0
    return np.concatenate(
        [
            norm_states.astype(np.float32),
            analog_feats.astype(np.float32),
            style_oh,
            expert_oh,
            signs.reshape(m, 1).astype(np.float32),
            np.clip(atr_rel.reshape(m, 1), 0.0, 0.5).astype(np.float32),
            portfolio_ctx.astype(np.float32),
        ],
        axis=1,
    )


class TemporalWalkForwardOrchestrator:
    """Chronological walk-forward trainer and simulator for TemporalNeuralOrchestratorNet."""

    def __init__(
        self,
        state_builder: MultiHorizonStateBuilder,
        config: Optional[WalkForwardConfig] = None,
        styles: Sequence[str] = STYLES,
        experts: Sequence[str] = EXPERTS,
    ):
        self.state_builder = state_builder
        self.config = config or WalkForwardConfig()
        self.styles = tuple(styles)
        self.experts = tuple(experts)
        self.style_to_id = {s: i for i, s in enumerate(self.styles)}
        self.expert_to_id = {e: i for i, e in enumerate(self.experts)}

        self.candidate_dim = (
            state_builder.state_dim
            + len(ANALOG_FEATURE_NAMES)
            + len(self.styles)
            + len(self.experts)
            + 2  # sign, atr_relative
            + len(PORTFOLIO_CONTEXT_NAMES)
        )

    def prepare_episodes(self, episodes: pd.DataFrame) -> pd.DataFrame:
        """Validates, normalizes timestamps, and attaches causal multi-horizon states."""
        required = {
            "symbol",
            "style",
            "expert_name",
            "direction",
            "decision_date",
            "entry_date",
            "exit_date",
            "net_return",
        }
        missing = required.difference(episodes.columns)
        if missing:
            raise ValueError(f"Faltan columnas requeridas en episodios: {sorted(missing)}")

        df = episodes.copy()
        for col in ("decision_date", "entry_date", "exit_date"):
            df[col] = pd.to_datetime(
                df[col], utc=True, errors="coerce"
            ).dt.as_unit("ns")
        df["net_return"] = pd.to_numeric(df["net_return"], errors="coerce")
        df = df.dropna(
            subset=["symbol", "style", "expert_name", "direction", "decision_date", "entry_date", "exit_date", "net_return"]
        ).copy()

        df = df[df["style"].isin(self.style_to_id) & df["expert_name"].isin(self.expert_to_id)].copy()
        if (df["exit_date"] < df["entry_date"]).any():
            raise ValueError("exit_date no puede ser anterior a entry_date.")
        if (df["entry_date"] < df["decision_date"]).any():
            raise ValueError("entry_date no puede ser anterior a decision_date.")

        df["sign"] = df["direction"].map({"largo": 1.0, "corto": -1.0}).astype(np.float32)
        if df["sign"].isna().any():
            raise ValueError("direction debe ser 'largo' o 'corto'.")

        if "episode_return_R_net" in df.columns:
            df["net_r"] = pd.to_numeric(df["episode_return_R_net"], errors="coerce").fillna(0.0).astype(np.float32)
        else:
            df["net_r"] = (df["net_return"] / 0.02).astype(np.float32)
        if "atr_relative" not in df.columns:
            df["atr_relative"] = 0.02
        else:
            df["atr_relative"] = pd.to_numeric(df["atr_relative"], errors="coerce").fillna(0.02).astype(np.float32)

        df["win"] = (df["net_return"] > 0).astype(np.float32)
        df["style_id"] = df["style"].map(self.style_to_id).astype(np.int32)
        df["expert_id"] = df["expert_name"].map(self.expert_to_id).astype(np.int32)
        df["decision_ns"] = df["decision_date"].astype("int64")
        df["entry_ns"] = df["entry_date"].astype("int64")
        df["exit_ns"] = df["exit_date"].astype("int64")

        df = df.sort_values(["entry_date", "symbol", "style", "expert_name"], kind="mergesort").reset_index(drop=True)
        return df

    def _fit_window(
        self,
        train_df: pd.DataFrame,
        train_states: np.ndarray,
        memory: CausalScenarioMemory,
        prev_model: Optional[TemporalNeuralOrchestratorNet] = None,
    ) -> TemporalNeuralOrchestratorNet:
        """Trains the orchestrator on chronological timestamp steps with strictly causal analog memory."""
        torch.manual_seed(self.config.seed)
        model = TemporalNeuralOrchestratorNet(self.candidate_dim)
        if prev_model is not None:
            model.load_state_dict(prev_model.state_dict())

        # Build causal training steps chronologically so each timestamp t only sees exit_ns <= t
        memory.clear()
        memory.fit_scaler(train_states)

        norm_states = memory.transform(train_states)
        style_ids = train_df["style_id"].to_numpy()
        expert_ids = train_df["expert_id"].to_numpy()
        signs = train_df["sign"].to_numpy()
        atr_rel = train_df["atr_relative"].to_numpy()
        entry_ns = train_df["entry_ns"].to_numpy()
        exit_ns = train_df["exit_ns"].to_numpy()
        wins = train_df["win"].to_numpy()
        net_r = train_df["net_r"].to_numpy()
        net_ret = train_df["net_return"].to_numpy(dtype=np.float32)
        symbols = train_df["symbol"].to_numpy()

        # Sort by entry_ns and walk chronologically to build causal analog features
        order_by_exit = np.argsort(exit_ns)
        exit_ptr = 0

        steps_data = []
        unique_entries, group_starts = np.unique(entry_ns, return_index=True)
        group_ends = np.append(group_starts[1:], len(train_df))
        n_steps = len(unique_entries)
        step_stride = max(1, n_steps // max(self.config.max_train_steps_per_window, 1))

        for step_idx, (t_ns, start, end) in enumerate(zip(unique_entries, group_starts, group_ends)):
            while exit_ptr < len(order_by_exit) and exit_ns[order_by_exit[exit_ptr]] <= t_ns:
                # Batch contiguous closed episodes for speed
                batch_end = exit_ptr + 1
                while batch_end < len(order_by_exit) and exit_ns[order_by_exit[batch_end]] <= t_ns:
                    batch_end += 1
                b_idx = order_by_exit[exit_ptr:batch_end]
                memory.add_episodes(
                    train_states[b_idx],
                    style_ids[b_idx],
                    expert_ids[b_idx],
                    signs[b_idx],
                    exit_ns[b_idx],
                    wins[b_idx],
                    net_r[b_idx],
                )
                exit_ptr = batch_end

            # Skip earliest warmup steps when memory has fewer than 10 closed episodes
            if len(memory) < 10 or (step_idx % step_stride != 0):
                continue

            sl = slice(start, end)
            m = end - start
            analog_feats = memory.query_batch(
                train_states[sl],
                style_ids[sl],
                expert_ids[sl],
                signs[sl],
                int(t_ns),
            )
            # Neutral training-time portfolio context + same-symbol candidate fraction
            _, sym_counts = np.unique(symbols[sl], return_inverse=True)
            counts_per_sym = np.bincount(sym_counts)
            same_sym_frac = counts_per_sym[sym_counts].astype(np.float32) / max(m, 1)
            port_ctx = np.column_stack([
                np.full(m, 0.85, dtype=np.float32),
                np.full(m, 0.15, dtype=np.float32),
                np.full(m, 0.15, dtype=np.float32),
                np.zeros(m, dtype=np.float32),
                same_sym_frac,
            ])
            x = _encode_candidate_matrix(
                norm_states[sl],
                analog_feats,
                style_ids[sl],
                expert_ids[sl],
                signs[sl],
                atr_rel[sl],
                port_ctx,
                len(self.styles),
                len(self.experts),
            )
            steps_data.append((
                torch.as_tensor(np.array(x, copy=True), dtype=torch.float32),
                torch.as_tensor(np.array(analog_feats[:, [0, 2]], copy=True), dtype=torch.float32),
                torch.tensor([0.85, 0.15], dtype=torch.float32),
                torch.as_tensor(np.array(net_ret[sl], copy=True), dtype=torch.float32),
                torch.as_tensor(np.array(wins[sl], copy=True), dtype=torch.float32),
                torch.as_tensor(np.array(net_r[sl], copy=True), dtype=torch.float32),
            ))

        if not steps_data:
            return model

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.lr, weight_decay=1e-4)
        rng = np.random.default_rng(self.config.seed)
        batch_size = 32
        ret_scale = max(float(np.std(net_ret)), 1e-4)

        model.train()
        for _ in range(self.config.epochs_per_window):
            perm = rng.permutation(len(steps_data))
            for b_start in range(0, len(perm), batch_size):
                b_indices = perm[b_start : b_start + batch_size]
                max_m = max(steps_data[i][0].shape[0] for i in b_indices)
                bs = len(b_indices)

                x_pad = torch.zeros((bs, max_m, self.candidate_dim), dtype=torch.float32)
                a_pad = torch.zeros((bs, max_m, 2), dtype=torch.float32)
                p_sum = torch.zeros((bs, 2), dtype=torch.float32)
                r_pad = torch.zeros((bs, max_m), dtype=torch.float32)
                w_pad = torch.zeros((bs, max_m), dtype=torch.float32)
                nr_pad = torch.zeros((bs, max_m), dtype=torch.float32)
                mask = torch.ones((bs, max_m), dtype=torch.bool)

                for row_i, step_i in enumerate(b_indices):
                    x_s, a_s, p_s, r_s, w_s, nr_s = steps_data[step_i]
                    m_i = x_s.shape[0]
                    x_pad[row_i, :m_i] = x_s
                    a_pad[row_i, :m_i] = a_s
                    p_sum[row_i] = p_s
                    r_pad[row_i, :m_i] = r_s
                    w_pad[row_i, :m_i] = w_s
                    nr_pad[row_i, :m_i] = nr_s
                    mask[row_i, :m_i] = False

                alloc_w, _, win_logits, pred_r = model(x_pad, a_pad, p_sum, padding_mask=mask)

                # Differentiable portfolio utility: maximize risk-adjusted return
                port_ret = (alloc_w * r_pad).sum(dim=1) / ret_scale
                port_var = ((alloc_w * (r_pad / ret_scale)) ** 2).sum(dim=1)
                utility = port_ret - self.config.risk_aversion * port_var

                # Auxiliary multi-task supervision for calibrated representations
                valid_f = (~mask).float()
                bce = nn.functional.binary_cross_entropy_with_logits(
                    win_logits, w_pad, reduction="none"
                )
                bce_loss = (bce * valid_f).sum() / valid_f.sum().clamp(min=1.0)
                mse_loss = (((pred_r - nr_pad) ** 2) * valid_f).sum() / valid_f.sum().clamp(min=1.0)

                loss = -utility.mean() + 0.15 * bce_loss + 0.05 * mse_loss
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

        model.eval()
        return model

    def run_walk_forward(
        self,
        episodes: pd.DataFrame,
        eval_start: Optional[pd.Timestamp] = None,
        eval_end: Optional[pd.Timestamp] = None,
    ) -> Dict[str, object]:
        """Runs chronological 2-year rolling training + out-of-sample walk-forward simulation."""
        df = self.prepare_episodes(episodes)
        if df.empty:
            raise ValueError("No hay episodios válidos para ejecutar el walk-forward.")

        raw_states = self.state_builder.build_for_queries(
            df["symbol"].tolist(), df["decision_date"]
        )

        min_date = df["entry_date"].min()
        max_date = df["exit_date"].max()
        if eval_start is None:
            eval_start = min_date + pd.Timedelta(days=self.config.train_window_days)
        else:
            eval_start = pd.Timestamp(eval_start)
            if eval_start.tzinfo is None:
                eval_start = eval_start.tz_localize("UTC")
        if eval_end is None:
            eval_end = max_date
        else:
            eval_end = pd.Timestamp(eval_end)
            if eval_end.tzinfo is None:
                eval_end = eval_end.tz_localize("UTC")

        if eval_start >= eval_end:
            raise ValueError("eval_start debe ser anterior a eval_end.")

        memory = CausalScenarioMemory(
            state_dim=self.state_builder.state_dim,
            top_k=self.config.top_k_analogs,
            combo_top_k=self.config.combo_top_k_analogs,
            max_capacity=self.config.max_memory_capacity,
        )

        cash = float(self.config.initial_capital)
        open_positions: List[Dict[str, object]] = []
        closed_trades: List[Dict[str, object]] = []
        equity_curve: List[Dict[str, object]] = []
        step_decisions: List[Dict[str, object]] = []
        window_logs: List[Dict[str, object]] = []

        model: Optional[TemporalNeuralOrchestratorNet] = None
        cursor = eval_start
        step_delta = pd.Timedelta(days=self.config.eval_step_days)
        train_delta = pd.Timedelta(days=self.config.train_window_days)

        # Seed memory with all episodes closed before eval_start
        pre_mask = df["exit_date"] <= eval_start
        pre_idx = np.flatnonzero(pre_mask.to_numpy())

        def settle_until(cutoff_ns: int) -> None:
            nonlocal cash
            remaining = []
            for pos in open_positions:
                if int(pos["exit_ns"]) <= cutoff_ns:
                    notional = float(pos["notional"])
                    net_ret = float(pos["net_return"])
                    pnl = max(notional * net_ret, -cash)
                    cash = max(0.0, cash + notional + pnl)
                    closed_trades.append({
                        **pos,
                        "pnl": pnl,
                        "cash_after": cash,
                    })
                else:
                    remaining.append(pos)
            open_positions[:] = remaining

        window_id = 0
        while cursor < eval_end:
            next_cursor = min(cursor + step_delta, eval_end)
            train_start = cursor - train_delta
            # Strictly only episodes whose exit_date <= cursor can train the model!
            train_mask = (df["exit_date"] <= cursor) & (df["entry_date"] >= train_start)
            train_idx = np.flatnonzero(train_mask.to_numpy())

            if len(train_idx) >= self.config.min_train_episodes:
                model = self._fit_window(
                    df.iloc[train_idx].reset_index(drop=True),
                    raw_states[train_idx],
                    memory,
                    prev_model=model,
                )
                window_logs.append({
                    "window_id": window_id,
                    "train_start": train_start.isoformat(),
                    "train_end": cursor.isoformat(),
                    "eval_start": cursor.isoformat(),
                    "eval_end": next_cursor.isoformat(),
                    "train_episodes": int(len(train_idx)),
                })
                if self.config.verbose:
                    print(
                        f"[Window {window_id}] train={train_start.date()}..{cursor.date()} ({len(train_idx):,} eps) "
                        f"-> eval={cursor.date()}..{next_cursor.date()} | cash+committed={cash + sum(float(p['notional']) for p in open_positions):,.2f}",
                        flush=True,
                    )

            # Rebuild causal memory up to `cursor` with the fitted scaler
            memory.clear()
            hist_idx = np.flatnonzero((df["exit_date"] <= cursor).to_numpy())
            if len(hist_idx) > 0:
                if not memory._fitted_scaler:
                    memory.fit_scaler(raw_states[hist_idx])
                memory.add_episodes(
                    raw_states[hist_idx],
                    df["style_id"].to_numpy()[hist_idx],
                    df["expert_id"].to_numpy()[hist_idx],
                    df["sign"].to_numpy()[hist_idx],
                    df["exit_ns"].to_numpy()[hist_idx],
                    df["win"].to_numpy()[hist_idx],
                    df["net_r"].to_numpy()[hist_idx],
                )

            eval_mask = (df["entry_date"] >= cursor) & (df["entry_date"] < next_cursor)
            eval_idx = np.flatnonzero(eval_mask.to_numpy())

            if model is not None and len(eval_idx) > 0:
                eval_sub = df.iloc[eval_idx]
                eval_entry_ns = eval_sub["entry_ns"].to_numpy()
                unique_t, g_starts = np.unique(eval_entry_ns, return_index=True)
                g_ends = np.append(g_starts[1:], len(eval_idx))

                # Also track newly closed episodes during this eval window so memory updates online!
                eval_exit_order = eval_idx[np.argsort(df["exit_ns"].to_numpy()[eval_idx])]
                eval_exit_ptr = 0

                for t_ns, gs, ge in zip(unique_t, g_starts, g_ends):
                    t_ns_int = int(t_ns)
                    settle_until(t_ns_int)

                    # Add newly closed episodes from this eval window into causal memory
                    while (
                        eval_exit_ptr < len(eval_exit_order)
                        and int(df["exit_ns"].iloc[eval_exit_order[eval_exit_ptr]]) <= t_ns_int
                    ):
                        b_end = eval_exit_ptr + 1
                        while (
                            b_end < len(eval_exit_order)
                            and int(df["exit_ns"].iloc[eval_exit_order[b_end]]) <= t_ns_int
                        ):
                            b_end += 1
                        b_idx = eval_exit_order[eval_exit_ptr:b_end]
                        memory.add_episodes(
                            raw_states[b_idx],
                            df["style_id"].to_numpy()[b_idx],
                            df["expert_id"].to_numpy()[b_idx],
                            df["sign"].to_numpy()[b_idx],
                            df["exit_ns"].to_numpy()[b_idx],
                            df["win"].to_numpy()[b_idx],
                            df["net_r"].to_numpy()[b_idx],
                        )
                        eval_exit_ptr = b_end

                    batch_idx = eval_idx[gs:ge]
                    m = len(batch_idx)
                    committed = sum(float(p["notional"]) for p in open_positions)
                    equity = cash + committed
                    if equity <= 0 or cash <= 0:
                        continue

                    sym_exposure: Dict[str, float] = {}
                    open_combos = set()
                    for p in open_positions:
                        sym_exposure[p["symbol"]] = sym_exposure.get(p["symbol"], 0.0) + float(p["notional"])
                        open_combos.add((p["symbol"], p["style"], p["expert_name"], p["direction"]))

                    b_syms = df["symbol"].to_numpy()[batch_idx]
                    b_styles = df["style_id"].to_numpy()[batch_idx]
                    b_experts = df["expert_id"].to_numpy()[batch_idx]
                    b_signs = df["sign"].to_numpy()[batch_idx]
                    b_atr = df["atr_relative"].to_numpy()[batch_idx]

                    analog_feats = memory.query_batch(
                        raw_states[batch_idx],
                        b_styles,
                        b_experts,
                        b_signs,
                        t_ns_int,
                    )
                    norm_s = memory.transform(raw_states[batch_idx])

                    cash_ratio = cash / max(equity, 1e-9)
                    exp_ratio = committed / max(equity, 1e-9)
                    pos_ratio = min(len(open_positions) / 10.0, 1.0)
                    _, sym_inv = np.unique(b_syms, return_inverse=True)
                    sym_cnts = np.bincount(sym_inv)
                    same_sym_frac = sym_cnts[sym_inv].astype(np.float32) / max(m, 1)
                    sym_exp_ratios = np.asarray(
                        [sym_exposure.get(str(s), 0.0) / max(equity, 1e-9) for s in b_syms],
                        dtype=np.float32,
                    )
                    port_ctx = np.column_stack([
                        np.full(m, cash_ratio, dtype=np.float32),
                        np.full(m, exp_ratio, dtype=np.float32),
                        np.full(m, pos_ratio, dtype=np.float32),
                        sym_exp_ratios,
                        same_sym_frac,
                    ])

                    x = _encode_candidate_matrix(
                        norm_s,
                        analog_feats,
                        b_styles,
                        b_experts,
                        b_signs,
                        b_atr,
                        port_ctx,
                        len(self.styles),
                        len(self.experts),
                    )
                    with torch.no_grad():
                        alloc_w, cash_w, win_logits, pred_r = model(
                            torch.from_numpy(x).unsqueeze(0),
                            torch.from_numpy(analog_feats[:, [0, 2]]).unsqueeze(0),
                            torch.tensor([[cash_ratio, exp_ratio]], dtype=torch.float32),
                        )
                    weights_np = alloc_w.squeeze(0).numpy()
                    cash_w_val = float(cash_w.item())
                    p_win_np = torch.sigmoid(win_logits).squeeze(0).numpy()
                    pred_r_np = pred_r.squeeze(0).numpy()

                    # Allocate capital subject to total exposure, per-symbol cap, and abstention threshold
                    max_total_add = max(0.0, self.config.max_total_exposure * equity - committed)
                    avail_budget = min(cash, max_total_add)

                    step_allocated = 0.0
                    # Process highest neural weight first
                    for rank_i in np.argsort(-weights_np):
                        w_i = float(weights_np[rank_i])
                        if w_i < self.config.min_allocation_pct:
                            continue
                        row = df.iloc[batch_idx[rank_i]]
                        combo_key = (row["symbol"], row["style"], row["expert_name"], row["direction"])
                        if combo_key in open_combos:
                            continue

                        cur_sym_exp = sym_exposure.get(row["symbol"], 0.0)
                        sym_room = max(0.0, self.config.max_symbol_exposure * equity - cur_sym_exp)
                        target_notional = w_i * equity
                        notional = min(target_notional, sym_room, avail_budget)
                        if notional < self.config.min_allocation_pct * equity * 0.5 or notional <= 0:
                            continue

                        cash -= notional
                        avail_budget -= notional
                        step_allocated += notional
                        sym_exposure[row["symbol"]] = cur_sym_exp + notional
                        open_combos.add(combo_key)
                        open_positions.append({
                            "symbol": row["symbol"],
                            "style": row["style"],
                            "expert_name": row["expert_name"],
                            "direction": row["direction"],
                            "entry_date": row["entry_date"],
                            "exit_date": row["exit_date"],
                            "exit_ns": int(row["exit_ns"]),
                            "notional": notional,
                            "net_return": float(row["net_return"]),
                            "neural_weight": w_i,
                            "cash_abstention_weight": cash_w_val,
                            "p_win_pred": float(p_win_np[rank_i]),
                            "net_r_pred": float(pred_r_np[rank_i]),
                            "analog_sim_max": float(analog_feats[rank_i, 0]),
                            "analog_eff_n": float(analog_feats[rank_i, 2]),
                            "analog_win_rate": float(analog_feats[rank_i, 3]),
                        })

                    t_ts = pd.Timestamp(t_ns_int, unit="ns", tz="UTC")
                    new_committed = sum(float(p["notional"]) for p in open_positions)
                    equity_curve.append({
                        "date": t_ts,
                        "equity": cash + new_committed,
                        "cash": cash,
                        "committed": new_committed,
                        "open_positions": len(open_positions),
                        "cash_abstention_weight": cash_w_val,
                    })
                    step_decisions.append({
                        "date": t_ts,
                        "candidates": int(m),
                        "allocated_notional": step_allocated,
                        "cash_abstention_weight": cash_w_val,
                    })

            cursor = next_cursor
            window_id += 1

        # Settle any remaining open positions at end of walk-forward
        if open_positions:
            max_exit_ns = max(int(p["exit_ns"]) for p in open_positions)
            settle_until(max_exit_ns)
            equity_curve.append({
                "date": pd.Timestamp(max_exit_ns, unit="ns", tz="UTC"),
                "equity": cash,
                "cash": cash,
                "committed": 0.0,
                "open_positions": 0,
                "cash_abstention_weight": 1.0,
            })

        trades_df = pd.DataFrame(closed_trades)
        curve_df = pd.DataFrame(equity_curve)
        decisions_df = pd.DataFrame(step_decisions)

        final_equity = float(cash)
        total_return_pct = (final_equity / self.config.initial_capital - 1.0) * 100.0
        win_rate = float((trades_df["pnl"] > 0).mean()) if not trades_df.empty else 0.0
        avg_abstention = float(decisions_df["cash_abstention_weight"].mean()) if not decisions_df.empty else 1.0

        # Check how often multiple style/technique combinations were held concurrently on same symbol
        multi_combo_symbols = 0
        if not trades_df.empty:
            # Count distinct style/expert combos per symbol executed
            combo_counts = trades_df.groupby("symbol")[["style", "expert_name"]].apply(
                lambda g: len(g.drop_duplicates())
            )
            multi_combo_symbols = int((combo_counts > 1).sum())

        summary = {
            "initial_capital": float(self.config.initial_capital),
            "final_equity": final_equity,
            "net_profit": final_equity - float(self.config.initial_capital),
            "total_return_pct": total_return_pct,
            "total_trades": int(len(trades_df)),
            "win_rate": win_rate,
            "avg_cash_abstention_weight": avg_abstention,
            "walk_forward_windows": int(len(window_logs)),
            "symbols_with_multiple_combos": multi_combo_symbols,
            "eval_start": eval_start.isoformat(),
            "eval_end": eval_end.isoformat(),
        }

        return {
            "summary": summary,
            "trades": trades_df,
            "equity_curve": curve_df,
            "decisions": decisions_df,
            "windows": window_logs,
        }
