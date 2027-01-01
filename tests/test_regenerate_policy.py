from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import procgen.validator as validator


def test_regenerate_until_valid_marks_original_seed_invalid_once(monkeypatch) -> None:
    tmp_path = (Path("outputs/test_tmp") / f"regenerate_{uuid.uuid4().hex}").resolve()
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    log_dir = Path("outputs/logs")

    class DummyInstance:
        pass

    monkeypatch.setattr(validator, "generate_instance", lambda seed, tier, disaster_family: DummyInstance())
    monkeypatch.setattr(
        validator,
        "validate",
        lambda instance: validator.ValidationReport(
            valid=False,
            oracle_save_rate=0.0,
            min_path_length_per_floor={},
            earliest_blockage_round=None,
            reasons=["invalid"],
        ),
    )

    result = validator.regenerate_until_valid(7, "easy", "fire", max_attempts=2)
    assert result is None
    lines = (log_dir / "invalid_seeds.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record == {"seed": 7, "tier": "easy", "disaster_family": "fire"}
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_regenerate_until_valid_returns_first_valid_attempt(monkeypatch) -> None:
    attempts: list[int] = []

    class DummyInstance:
        def __init__(self, seed: int) -> None:
            self.seed = seed

    monkeypatch.setattr(validator, "generate_instance", lambda seed, tier, disaster_family: DummyInstance(seed))

    def fake_validate(instance):
        attempts.append(instance.seed)
        return validator.ValidationReport(
            valid=instance.seed == 9,
            oracle_save_rate=0.75,
            min_path_length_per_floor={0: 1},
            earliest_blockage_round=None,
            reasons=[] if instance.seed == 9 else ["invalid"],
        )

    monkeypatch.setattr(validator, "validate", fake_validate)
    instance, report = validator.regenerate_until_valid(7, "easy", "fire", max_attempts=5)
    assert instance.seed == 9
    assert report.valid is True
    assert attempts == [7, 8, 9]


def test_regeneration_preserves_explicit_layout_on_every_attempt(monkeypatch) -> None:
    attempts = []

    def fake_generate(seed, tier, disaster_family, *, layout_profile):
        attempts.append((seed, tier, disaster_family, layout_profile))
        return seed

    def fake_validate(seed):
        return validator.ValidationReport(seed == 8, 1.0, {}, None, [])

    monkeypatch.setattr(validator, "generate_instance", fake_generate)
    monkeypatch.setattr(validator, "validate", fake_validate)

    instance, report = validator.regenerate_until_valid(7, "easy", "fire", layout_profile="shared_stair")

    assert instance == 8
    assert report.valid
    assert attempts == [(7, "easy", "fire", "shared_stair"), (8, "easy", "fire", "shared_stair")]


def test_regeneration_skips_excluded_seeds(monkeypatch) -> None:
    attempts = []

    def generate(seed, tier, family):
        attempts.append(seed)
        return seed

    monkeypatch.setattr(validator, "generate_instance", generate)
    monkeypatch.setattr(validator, "validate", lambda seed: validator.ValidationReport(seed > 7, 1.0, {}, None, []))
    instance, _ = validator.regenerate_until_valid(7, "easy", "fire", excluded_seeds={8, 9})

    assert attempts == [7, 10]
    assert instance == 10
