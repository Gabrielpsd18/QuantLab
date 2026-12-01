"""Global-date walk-forward validation and leakage controls."""

from .splits import (
    DEFAULT_WALK_FORWARD_FOLDS,
    FinalTestGuard,
    WalkForwardFold,
    split_episode_fold,
)
from .admission import AssetAdmissionReviewer
from .cpcv import CombinatorialPurgedCV, CPCVSplit
from .deflated_sharpe import compute_deflated_sharpe_ratio, DeflatedSharpeResult
from .metrics_v3 import build_v3_evaluation_report, V3EvaluationReport
from .v3_backtester import V3WalkForwardBacktester, BacktestRunResult

__all__ = [
    "DEFAULT_WALK_FORWARD_FOLDS",
    "AssetAdmissionReviewer",
    "FinalTestGuard",
    "WalkForwardFold",
    "split_episode_fold",
    "CombinatorialPurgedCV",
    "CPCVSplit",
    "compute_deflated_sharpe_ratio",
    "DeflatedSharpeResult",
    "build_v3_evaluation_report",
    "V3EvaluationReport",
    "V3WalkForwardBacktester",
    "BacktestRunResult",
]
