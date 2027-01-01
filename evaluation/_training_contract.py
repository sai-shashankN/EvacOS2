from __future__ import annotations

"""Single contract surface between evaluation/ and the training package."""

from training import (
    policy_adapter as _policy_adapter,
    reward as _reward,
    rollout as _rollout,
    scope_router as _scope_router,
)

Policy = _policy_adapter.Policy
RoleRoutedPolicy = _policy_adapter.RoleRoutedPolicy
ScopeRoutedFloorPolicy = _policy_adapter.ScopeRoutedFloorPolicy
StubPolicy = _policy_adapter.StubPolicy
hf_policy_factory = _policy_adapter.hf_policy_factory
RewardNormalizer = _reward.RewardNormalizer
collect_batch = _rollout.collect_batch
collect_episode = _rollout.collect_episode
ScopeDecision = _scope_router.ScopeDecision
route_scope = _scope_router.route_scope

__all__ = [
    "Policy",
    "RoleRoutedPolicy",
    "ScopeRoutedFloorPolicy",
    "RewardNormalizer",
    "ScopeDecision",
    "collect_batch",
    "collect_episode",
    "StubPolicy",
    "hf_policy_factory",
    "route_scope",
]
