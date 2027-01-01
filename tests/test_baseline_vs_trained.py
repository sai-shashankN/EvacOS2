import csv
import json
import math
import shutil
import uuid
from pathlib import Path

from evaluation.baseline_vs_trained import run_comparison
from training.policy_adapter import StubPolicy


def _tmp_dir() -> Path:
    path = Path(".phase19_test_tmp") / f"baseline_vs_trained_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_run_comparison_skip_trained_writes_nan():
    tmp_dir = _tmp_dir()
    output_csv = tmp_dir / "baseline_vs_trained.csv"
    try:
        run_comparison(
            trained_checkpoint=None,
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            output_csv=output_csv,
            skip_trained=True,
        )
        with output_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        assert set(rows[0]) == {
            "tier",
            "seed",
            "disaster_family",
            "role",
            "metric",
            "baseline",
            "trained",
            "delta",
            "rationale_mode",
            "schema_version",
        }
        assert math.isnan(float(rows[0]["trained"]))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_comparison_row_count_matches_roles_times_metrics():
    tmp_dir = _tmp_dir()
    output_csv = tmp_dir / "baseline_vs_trained.csv"
    try:
        run_comparison(
            trained_checkpoint=None,
            tiers=("easy",),
            seeds=(42,),
            disaster_families=("fire",),
            output_csv=output_csv,
            skip_trained=True,
        )
        with output_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        role_metric_rows = 1 * 1 * 1 * 2 * 5
        extra_metric_rows = 2  # Team composite and floor route target diagnostics.
        assert len(rows) == role_metric_rows + extra_metric_rows
        assert any(row["role"] == "team" and row["metric"] == "eval_score_pct" for row in rows)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_comparison_exports_one_row_per_episode_and_paired_intervals(monkeypatch):
    tmp_dir = _tmp_dir()
    monkeypatch.setitem(run_comparison.__globals__, "_trained_factory", lambda *args, **kwargs: StubPolicy)
    try:
        result = run_comparison(
            trained_checkpoint=tmp_dir,
            seeds=(42, 123),
            disaster_families=("fire",),
            max_rounds=2,
            output_csv=tmp_dir / "baseline_vs_trained.csv",
        )
        with result.episode_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert {(row["label"], row["seed"]) for row in rows} == {
            ("baseline", "42"), ("baseline", "123"), ("trained", "42"), ("trained", "123"),
        }
        assert len(rows) == 4
        assert all(row["max_rounds"] == "2" for row in rows)
        assert all(isinstance(json.loads(row["parse_failure_counts_by_role"]), dict) for row in rows)
        summary = json.loads(result.paired_summary_json.read_text(encoding="utf-8"))
        assert {row["metric"] for row in summary["by_tier_and_family"]} == {
            "save_rate", "loss_rate", "unresolved_rate", "invalid_action_rate",
        }
        assert all(row["pairs"] == 2 and row["ci_95"] == [0.0, 0.0] for row in summary["by_tier_and_family"])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
