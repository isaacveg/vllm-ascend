# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from queue import Queue
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.eplb import eplb_state as upstream_state
from vllm.distributed.eplb.policy import DefaultEplbPolicy

from vllm_ascend.ascend_config import EplbConfig, StairConfig, TaElbConfig
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.distributed.eplb import eplb_state
from vllm_ascend.distributed.eplb.eplb_state import AscendEplbLayerState, AscendEplbState
from vllm_ascend.distributed.eplb.policy.factory import create_eplb_policy
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy
from vllm_ascend.distributed.eplb.policy.ta_elb import (
    EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS as TABLE_ROWS,
)
from vllm_ascend.distributed.eplb.policy.ta_elb import (
    TaDefaultEplbPolicy,
    _quantize_routing_probabilities,
    _tree_waterfill,
    build_ta_expert_replica_routing_table,
    compute_expected_cross_domain_traffic,
    resolve_topology_hierarchy,
)
from vllm_ascend.ops.fused_moe import eplb as eplb_ops
from vllm_ascend.patch.platform import patch_eplb, patch_fused_moe
from vllm_ascend.platform import _validate_eplb_config
from vllm_ascend.worker.v2 import eplb as controller_module

_TWO_NODES = np.array([0, 0, 1, 1])
_WAIT_TIMEOUT_SECONDS = 10


def _layer_state(monkeypatch, ep_rank, num_ranks, logical_map, counts, local_expert_count):
    monkeypatch.setattr(
        eplb_state, "get_ep_group", lambda: SimpleNamespace(world_size=num_ranks, rank_in_group=ep_rank)
    )
    layer = AscendEplbLayerState()
    layer.set_layer_state(
        0, torch.zeros((1, num_ranks * local_expert_count), dtype=torch.int32), logical_map[None], counts[None]
    )
    return layer


def test_default_off_keeps_stair_fields_policies_and_device_routing(monkeypatch):
    config = EplbConfig()
    assert not config.ta_elb_config.enabled
    assert not config.ta_elb_config.placement_enabled
    assert not config.ta_elb_config.routing_enabled
    assert tuple(field.name for field in fields(StairConfig)) == (
        "load_window_bins",
        "load_risk_quantile",
        "relative_balance_threshold",
        "absolute_balance_threshold",
        "rank_transfer_limit",
        "cross_node_transfer_limit",
        "replica_search_num_stages",
        "replica_search_radius",
        "replica_search_beam_size",
        "placement_search_backtrack_limit",
    )
    for ta_config in (None, config.ta_elb_config, TaElbConfig(enabled=True, enable_topology_placement=False)):
        assert type(create_eplb_policy("default", config.stair_config, ta_config)) is DefaultEplbPolicy
        stair = create_eplb_policy("stair", config.stair_config, ta_config)
        assert type(stair) is StairEplbPolicy
        assert stair.ta_elb_config is None

    logical_map = torch.tensor([[0, 2], [1, -1]])
    counts = torch.tensor([2, 1])
    layer = _layer_state(monkeypatch, 1, 2, logical_map, counts, 2)
    table = layer.expert_replica_routing_table
    expected = eplb_ops.build_expert_replica_routing_table(logical_map, counts, 1)
    torch.testing.assert_close(table, expected)
    layer.refresh_expert_replica_routing_table()
    assert layer.expert_replica_routing_table is table
    assert layer.shared_expert_replica_routing_table is None


@pytest.mark.parametrize("field", ["enabled", "enable_topology_placement", "enable_topology_routing"])
@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_ta_elb_switches_are_strict_booleans(field, value):
    with pytest.raises(ValueError, match="booleans"):
        TaElbConfig(**{field: value})


@pytest.mark.parametrize("field", ["ranks_per_node", "subnode_group_size"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 2.0, "2"])
def test_ta_elb_group_sizes_are_strict_positive_integers(field, value):
    with pytest.raises(ValueError, match="positive integers"):
        TaElbConfig(**{field: value})


def test_ta_elb_nested_config_and_divisibility():
    config = EplbConfig(
        ta_elb_config={
            "enabled": True,
            "enable_topology_routing": False,
            "ranks_per_node": 1,
            "subnode_group_size": 1,
        }
    ).ta_elb_config
    assert config.placement_enabled
    assert not config.routing_enabled
    assert config.ranks_per_node == config.subnode_group_size == 1
    with pytest.raises(ValueError, match="divisible"):
        TaElbConfig(ranks_per_node=3, subnode_group_size=2)


@pytest.mark.parametrize(
    ("use_v2", "enable_eplb", "topology", "error", "message"),
    [
        (False, False, {"enabled": False}, ValueError, "only supported by Model Runner V2"),
        (True, False, [], TypeError, "must be a dictionary"),
        (True, False, None, TypeError, "must be a dictionary"),
        (
            True,
            False,
            {"enabled": True},
            ValueError,
            r"additional_config\.eplb_config\.ta_elb_config requires --enable-eplb",
        ),
        (True, False, {"enabled": False}, None, None),
        (True, True, {"enabled": True}, None, None),
    ],
)
def test_validate_ta_elb_platform_config(monkeypatch, use_v2, enable_eplb, topology, error, message):
    monkeypatch.delenv("DYNAMIC_EPLB", raising=False)
    monkeypatch.delenv("EXPERT_MAP_RECORD", raising=False)
    config = SimpleNamespace(
        use_v2_model_runner=use_v2,
        additional_config={"eplb_config": {"ta_elb_config": topology}},
        parallel_config=SimpleNamespace(
            enable_eplb=enable_eplb,
            enable_elastic_ep=False,
            eplb_config=SimpleNamespace(use_async=True, communicator="torch_gloo"),
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
    )
    if error is None:
        _validate_eplb_config(config)
    else:
        with pytest.raises(error, match=message):
            _validate_eplb_config(config)


def test_resolve_topology_groups_interleaved_ranks_within_unequal_nodes():
    physical_nodes = np.array([9, 4, 4, 9, 4, 4])
    nodes, subnodes, levels = resolve_topology_hierarchy(6, physical_nodes, subnode_group_size=2)
    np.testing.assert_array_equal(nodes, [0, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(subnodes, [0, 1, 1, 0, 2, 2])
    np.testing.assert_array_equal(levels, [np.arange(6), subnodes, nodes, np.zeros(6)])
    override, _, _ = resolve_topology_hierarchy(6, physical_nodes, ranks_per_node=3)
    np.testing.assert_array_equal(override, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(resolve_topology_hierarchy(6)[0], np.zeros(6))
    for kwargs, message in (
        ({"physical_node_ids": physical_nodes[None]}, "one node ID per rank"),
        ({"ranks_per_node": 4}, "divisible by ranks_per_node"),
        ({"physical_node_ids": physical_nodes, "subnode_group_size": 3}, "divisible by subnode_group_size"),
    ):
        with pytest.raises(ValueError, match=message):
            resolve_topology_hierarchy(6, **kwargs)


def _routing_tables(logical_map, counts, local_expert_count, nodes, subnodes=None):
    return np.stack(
        [
            build_ta_expert_replica_routing_table(
                logical_map,
                counts,
                rank,
                len(nodes),
                local_expert_count,
                nodes,
                subnodes,
                out_device=torch.device("cpu"),
            ).numpy()
            for rank in range(len(nodes))
        ]
    )


@pytest.mark.parametrize(("num_nodes", "ranks_per_node", "extra"), [(4, 4, 0), (2, 16, 1), (4, 16, 1), (18, 16, 1)])
def test_tree_routing_matches_the_cross_node_lower_bound(num_nodes, ranks_per_node, extra):
    num_ranks = num_nodes * ranks_per_node
    nodes, subnodes, levels = resolve_topology_hierarchy(num_ranks, ranks_per_node=ranks_per_node)
    replica_ranks = np.r_[np.arange(num_nodes) * ranks_per_node, np.arange(1, extra + 1)]
    replica_ranks.sort()
    copies = len(replica_ranks)
    placement = np.ones((num_ranks, 1), dtype=np.int64)
    placement[replica_ranks] = 0
    loads = np.array([1.0, 0.0])
    lower_bound = compute_expected_cross_domain_traffic(placement, nodes, loads)
    replica_nodes = nodes[replica_ranks]
    remote = nodes[:, None] != replica_nodes
    deficit = 1 / num_nodes - np.bincount(replica_nodes) / copies
    assert lower_bound == pytest.approx(sum(np.maximum(deficit, 0)))
    if num_nodes == 18:
        assert lower_bound == pytest.approx(17 / (18 * 19))

    flow = _tree_waterfill(levels, replica_ranks)
    np.testing.assert_allclose(flow.sum(axis=0), 1 / copies, atol=1e-15, rtol=0)
    np.testing.assert_allclose(flow.sum(axis=1), 1 / num_ranks, atol=1e-15, rtol=0)
    assert flow[remote].sum() == pytest.approx(lower_bound, abs=1e-15)

    logical_map = torch.from_numpy(replica_ranks[::-1].copy())[None]
    tables = _routing_tables(logical_map, torch.tensor([copies]), 1, nodes, subnodes)[:, :, 0]
    assert tables.dtype == np.int32
    hits = (tables[:, :, None] == replica_ranks).sum(axis=1)
    replica_share = hits.sum(axis=0) / tables.size
    assert np.all(np.abs(replica_share * copies - 1) < copies / TABLE_ROWS)
    # Largest-remainder rounding changes each source/replica total by less than one row.
    np.testing.assert_array_less(np.abs(hits - flow * tables.size), 1)
    allowed_remote = (deficit[nodes, None] > 0) & (deficit[replica_nodes] < 0)
    assert not np.any(hits[remote & ~allowed_remote])
    if extra:
        # In these fixtures only node 0 has surplus. The finite table can
        # round the total to either side of the exact continuous bound.
        assert abs(hits[remote].sum() / tables.size - lower_bound) < 1 / TABLE_ROWS
    else:
        assert hits[remote].sum() == 0
        assert np.all(tables[replica_ranks] == replica_ranks[:, None])


def test_tree_routing_uses_rank_then_subnode_then_node_before_remote():
    nodes, subnodes, levels = resolve_topology_hierarchy(6, np.array([0, 0, 1, 1, 1, 1]), subnode_group_size=2)
    replica_ranks = np.array([0, 2])
    flow = _tree_waterfill(levels, replica_ranks)
    np.testing.assert_allclose(
        flow,
        np.array([[2, 0], [2, 0], [0, 2], [0, 2], [1, 1], [1, 1]]) / 12,
        atol=1e-15,
    )
    tables = _routing_tables(torch.tensor([[0, 2]]), torch.tensor([2]), 1, nodes, subnodes)
    np.testing.assert_array_equal(tables[:4, :, 0], np.broadcast_to([[0], [0], [2], [2]], (4, TABLE_ROWS)))
    np.testing.assert_array_equal((tables[4:, :, 0] == 0).sum(axis=1), [TABLE_ROWS // 2] * 2)


def test_tree_routing_supports_more_replicas_than_ranks_and_ignores_padding():
    nodes = np.array([0, 1])
    logical_map = torch.tensor([[4, 0, 3, 2, 1, -1], [-1, 5, -1, -1, -1, -1]])
    tables = _routing_tables(logical_map, torch.tensor([5, 2]), 3, nodes)
    np.testing.assert_array_equal(np.unique(tables[0, :, 0]), [0, 1, 2])
    assert np.sum(tables[1, :, 0] < 3) == pytest.approx(TABLE_ROWS / 5, abs=1)
    assert np.all(tables[:, :, 1] == 5)


@pytest.mark.parametrize(("logical_map", "count"), [([0], 0), ([0], 2), ([-1], 1), ([4], 1)])
def test_tree_routing_rejects_invalid_replica_maps(logical_map, count):
    with pytest.raises(ValueError, match="EPLB replica"):
        build_ta_expert_replica_routing_table(
            torch.tensor([logical_map]), torch.tensor([count]), 0, 2, 2, np.array([0, 1])
        )


def test_quota_rounding_ties_are_stable_at_replica_index():
    evenly_split = np.array([[1 / 3, 1 / 3, 1 / 3], [1 / 3 - 2e-16, 1 / 3, 1 / 3 + 2e-16]])
    np.testing.assert_array_equal(_quantize_routing_probabilities(evenly_split), [[342, 341, 341]] * 2)


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 64, TABLE_ROWS])
def test_bit_reversal_prefix_bounds(batch):
    nodes = np.repeat(np.arange(2), 4)
    replica_ranks = np.array([0, 4, 5])
    logical_map = torch.from_numpy(replica_ranks)[None].repeat(3, 1)
    tables = _routing_tables(logical_map, torch.tensor([3, 3, 3]), 1, nodes)
    for replica in replica_ranks:
        quota = np.count_nonzero(tables == replica, axis=1)
        hits = np.count_nonzero(tables[:, :batch] == replica, axis=1)
        assert np.max(np.abs(hits - quota * batch / TABLE_ROWS)) <= 1


def test_equal_quota_ranks_do_not_collide_on_row_zero():
    # Ranks 2–5 have identical 50/50 quotas. Every phase is even, so
    # translating through an alternating table would always return replica 0.
    nodes = np.zeros(6, dtype=np.int64)
    logical_map = torch.tensor([[0, 1], [0, 1]])
    tables = _routing_tables(logical_map, torch.tensor([2, 2]), 1, nodes)
    np.testing.assert_array_equal(tables[:2, :, 0], np.broadcast_to([[0], [1]], (2, TABLE_ROWS)))
    np.testing.assert_array_equal(tables[2:, 0, 0], [0, 0, 1, 1])
    assert not np.array_equal(tables[2:, :, 0], tables[2:, :, 1])


def test_local_only_replica_routing_would_overload_the_single_replica():
    nodes = np.repeat(np.arange(2), 16)
    replica_ranks = np.array([0, 16, 17])
    tables = _routing_tables(torch.from_numpy(replica_ranks)[None], torch.tensor([3]), 1, nodes)[:, :, 0]
    local_only_share = np.bincount(nodes)[nodes[replica_ranks]] / len(nodes)
    local_only_share /= np.bincount(nodes[replica_ranks])[nodes[replica_ranks]]
    np.testing.assert_array_equal(local_only_share * 3, [1.5, 0.75, 0.75])
    balanced_share = np.array([np.mean(tables == rank) for rank in replica_ranks])
    np.testing.assert_allclose(balanced_share * 3, 1, atol=3 / TABLE_ROWS, rtol=0)
    flow = _tree_waterfill(resolve_topology_hierarchy(len(nodes), nodes)[2], replica_ranks)
    np.testing.assert_allclose(3 * flow.sum(axis=0), 1, atol=1e-15, rtol=0)


def test_default_pigeonhole_fixture_and_slot_preservation():
    weights = torch.tensor([[9.0, 5.0, 3.0, 3.0]])
    policy = TaDefaultEplbPolicy(TaElbConfig(enabled=True))
    placement = policy.rebalance_experts(weights, 8, 2, 2, 4)
    np.testing.assert_array_equal(np.bincount(placement.numpy().ravel()), [4, 2, 1, 1])
    assert all(len(set(row)) == 2 for row in placement.reshape(4, 2).tolist())
    old_layout = placement.reshape(4, 2).flip((1,)).reshape_as(placement)
    assert not torch.equal(placement, old_layout)
    torch.testing.assert_close(policy.rebalance_experts(weights, 8, 2, 2, 4, old_layout), old_layout)


def test_default_handles_expert_with_more_copies_than_ranks():
    policy = TaDefaultEplbPolicy(TaElbConfig(enabled=True))
    weights = torch.tensor([[90.0, 1.0, 1.0]])
    placement = policy.rebalance_experts(weights, 12, 1, 2, 4).numpy().reshape(4, 3)
    np.testing.assert_array_equal(np.bincount(placement.ravel()), [10, 1, 1])
    np.testing.assert_array_equal(np.sort((placement == 0).sum(axis=1)), [2, 2, 3, 3])


def test_default_swaps_a_remainder_when_every_open_rank_already_hosts_the_expert(monkeypatch):
    weights = torch.tensor([[3.0, 8.0, 18.0, 0.0, 0.0, 9.0, 5.0]])
    copies = np.array([[1, 1, 1, 1, 2, 1, 1]])
    policy = TaDefaultEplbPolicy(TaElbConfig(enabled=True))
    policy.set_rank_node_ids(np.array([0, 0, 0, 1]))
    monkeypatch.setattr(policy, "replicate_experts", lambda *_args: (None, copies))
    # The uneven discovered topology creates an open rank already hosting
    # expert 4. The second copy needs a slot vacated by another expert.
    layout = policy.rebalance_experts(weights, 8, 1, 1, 4).numpy().reshape(4, 2)
    np.testing.assert_array_equal(layout, [[2, 3], [0, 5], [4, 6], [1, 4]])
    np.testing.assert_array_equal(np.bincount(layout.ravel()), copies[0])


def test_stair_compares_base_placement_when_topology_lpt_is_less_balanced(monkeypatch):
    means = np.array([3, 3, 3, 2, 1], dtype=np.float64)
    replicas = np.array([2, 2, 2, 1, 1])
    current = np.array([[0, 1], [0, 1], [2, 3], [2, 4]])
    monkeypatch.setattr(StairEplbPolicy, "incremental_replica_candidates", lambda *_args, **_kwargs: [replicas])

    plan = StairEplbPolicy.plan_layer(
        means[None], np.ones(1, dtype=np.int64), current, _TWO_NODES, StairConfig(), ta_node_ids=_TWO_NODES
    )

    assert plan is not None
    assert plan.predicted_imbalance.mean_ratio == 1.0
    assert plan.predicted_imbalance.p95_ratio == 1.0


@pytest.mark.parametrize("traffic_can_improve", [False, True])
def test_stair_only_moves_at_equal_balance_for_lower_traffic(traffic_can_improve):
    current = np.array([[0, 1], [0, 1], [2, 3], [2, 3]])
    samples = np.ones((1, 4))
    topology = _TWO_NODES if traffic_can_improve else np.zeros(4, dtype=np.int64)
    plan = StairEplbPolicy.plan_layer(
        samples, np.ones(1, dtype=np.int64), current, _TWO_NODES, StairConfig(), ta_node_ids=topology
    )
    if traffic_can_improve:
        assert plan is not None and plan.predicted_imbalance.mean_ratio == 1
        assert compute_expected_cross_domain_traffic(plan.placement.rank_expert_ids, topology) == 0
    else:
        assert plan is None


def test_stair_later_base_replica_candidate_can_improve_mean_imbalance():
    samples = np.array([[24, 12, 28, 24, 31, 4, 16], [1, 37, 15, 30, 7, 26, 34], [39, 26, 30, 0, 1, 33, 39]])
    current = np.array([[0, 1, 4], [3, 2, 1], [2, 0, 6], [1, 5, 4]])
    counts = np.ones(len(samples), dtype=np.int64)
    config = StairConfig(replica_search_beam_size=8)
    baseline = StairEplbPolicy.plan_layer(samples, counts, current, _TWO_NODES, config)
    topology = StairEplbPolicy.plan_layer(samples, counts, current, _TWO_NODES, config, ta_node_ids=_TWO_NODES)
    assert baseline is not None and topology is not None
    assert topology.predicted_imbalance.mean_ratio <= baseline.predicted_imbalance.mean_ratio + 1e-9


def _ablation_placements(policy_name, use_ta, weights):
    config = TaElbConfig(enabled=True, enable_topology_placement=use_ta)
    policy = create_eplb_policy(policy_name, StairConfig(), config)
    if policy_name == "default":
        mapping = policy.rebalance_experts(torch.from_numpy(weights[None]), 8, 2, 2, 4)
        return mapping.numpy().reshape(4, 2)
    current = np.array([[0, 1], [0, 1], [0, 2], [0, 3]])
    plan = policy.plan_rebalance(
        weights[None, None],
        current[None],
        np.array([np.nan]),
        _TWO_NODES,
        policy.config,
        ta_elb_config=policy.ta_elb_config,
    )
    return plan.rank_expert_ids[0]


@pytest.mark.parametrize("policy_name", ["default", "stair"])
def test_eplb_placement_and_routing_ablation(policy_name):
    weights = np.ones(4)
    mean_ratios = {}
    cross_traffic = {}
    for placement_enabled in (False, True):
        layout = _ablation_placements(policy_name, placement_enabled, weights)
        rank_loads = (weights / np.bincount(layout.ravel()))[layout].sum(axis=1)
        mean_ratios[placement_enabled] = rank_loads.max() / rank_loads.mean()
        logical_map, counts = upstream_state.compute_logical_maps(torch.from_numpy(layout.reshape(1, -1)), len(weights))
        for routing_enabled in (False, True):
            if routing_enabled:
                tables = _routing_tables(logical_map[0], counts[0], layout.shape[1], _TWO_NODES)
            else:
                tables = np.stack(
                    [eplb_ops.build_expert_replica_routing_table(logical_map[0], counts[0], rank) for rank in range(4)]
                )
            remote = _TWO_NODES[tables // layout.shape[1]] != _TWO_NODES[:, None, None]
            cross_traffic[placement_enabled, routing_enabled] = remote.mean()
    assert mean_ratios[True] <= mean_ratios[False]
    assert cross_traffic[True, True] == 0
    for arm in [(False, False), (False, True), (True, False)]:
        assert cross_traffic[arm] >= 0.25


def test_stair_topology_override_preserves_physical_migration_budgets():
    physical_nodes = np.array([0, 1, 0, 1])
    # The balanced plan swaps experts between ranks 0 and 2 (same physical
    # node, separate TA nodes). Using the TA IDs as migration domains would block it.
    current = np.array([[[0, 1], [4, 5], [2, 3], [6, 7]]])
    samples = np.array([[[8.0, 7.0, 6.0, 5.0, 7.0, 6.0, 7.0, 6.0]]])
    stair_config = StairConfig(rank_transfer_limit=1, cross_node_transfer_limit=0)
    plan = StairEplbPolicy.plan_rebalance(
        samples,
        current,
        np.array([np.nan]),
        physical_nodes,
        stair_config,
        ta_elb_config=TaElbConfig(enabled=True, ranks_per_node=2, subnode_group_size=1),
    )
    StairEplbPolicy.validate_plan(current, plan, 8, physical_nodes, 1, 0)
    assert plan.predicted_mean_ratios[0] == 1.0
    assert np.any(_TWO_NODES[plan.source_rank_ids] != _TWO_NODES[None, :, None])
    assert np.all(physical_nodes[plan.source_rank_ids] == physical_nodes[None, :, None])


def test_stair_subprocess_plans_with_ta_topology():
    weights = np.ones((1, 1, 4))
    current = np.array([[[0, 1], [0, 1], [0, 2], [0, 3]]])
    anchors = np.array([np.nan])
    policy = StairEplbPolicy(StairConfig(), TaElbConfig(enabled=True, ranks_per_node=2))
    # Use a single discovered physical node so the child must receive the override.
    physical_nodes = np.zeros(4, dtype=np.int64)
    try:
        plan = policy._plan_in_subprocess(weights, current, anchors, physical_nodes, policy.config)
        plain = StairEplbPolicy.plan_rebalance(weights, current, anchors, physical_nodes, policy.config)
        assert compute_expected_cross_domain_traffic(plan.rank_expert_ids[0], _TWO_NODES) == 0
        assert compute_expected_cross_domain_traffic(plain.rank_expert_ids[0], _TWO_NODES) > 0
        plan_again = policy._plan_in_subprocess(weights, current, anchors, physical_nodes, policy.config)
        np.testing.assert_array_equal(plan_again.rank_expert_ids, plan.rank_expert_ids)
    finally:
        policy._stop_planner_process()


@pytest.mark.parametrize("from_mapping", [False, True])
def test_state_initializes_topology_and_keeps_configured_default_policy(monkeypatch, from_mapping):
    topology = TaElbConfig(enabled=True, ranks_per_node=2)
    policy = create_eplb_policy("default", StairConfig(), topology)
    assert isinstance(policy, TaDefaultEplbPolicy)
    old_policy = upstream_state.EPLB_POLICIES["default"]
    parallel = SimpleNamespace(eplb_config=SimpleNamespace(policy="default", use_async=True))
    model_config = SimpleNamespace(compute_hash=lambda: "model")
    logical_map = torch.tensor([[0, 2], [1, 3]])
    counts = torch.tensor([2, 2])
    layer = _layer_state(monkeypatch, 0, 4, logical_map, counts, 1)
    model = SimpleNamespace(moe_layers=[SimpleNamespace(eplb_state=layer)])
    physical_nodes = np.array([0, 1, 0, 1])
    discover = MagicMock(return_value=physical_nodes)
    monkeypatch.setattr(AscendEplbState, "get_rank_node_ids", discover)

    def initialize(state, parallel_config, device):
        state.parallel_config = parallel_config
        state.cuda_device_index = 0
        state.model_states = {}

    def add(state, model, model_config):
        assert upstream_state.EPLB_POLICIES["default"] is policy
        state.policy = upstream_state.EPLB_POLICIES["default"]
        state.model_states[model_config.compute_hash()] = SimpleNamespace(model=model)

    def load_mapping(cls, model, model_config, device, parallel_config, expanded_physical_to_logical):
        state = cls(parallel_config, device)
        state.add_model(model, model_config)
        logical_map.copy_(expanded_physical_to_logical)
        return state

    monkeypatch.setattr(upstream_state.EplbState, "__init__", initialize)
    monkeypatch.setattr(upstream_state.EplbState, "add_model", add)
    monkeypatch.setattr(upstream_state.EplbState, "from_mapping", classmethod(load_mapping))
    device = torch.device("cpu")
    if from_mapping:
        mapping = torch.tensor([[1, 3], [0, 2]])
        state = AscendEplbState.from_mapping(
            model, model_config, device, parallel, mapping, policy=policy, ta_elb_config=topology
        )
    else:
        state = AscendEplbState(parallel, device, policy, ta_elb_config=topology)
        state.add_model(model, model_config)

    discover.assert_called_once_with()
    assert policy._rank_node_ids is physical_nodes
    assert state.policy is policy
    assert upstream_state.EPLB_POLICIES["default"] is old_policy
    assert state.ta_elb_routing_enabled
    expected = build_ta_expert_replica_routing_table(logical_map, counts, 0, 4, 1, _TWO_NODES)
    torch.testing.assert_close(layer.expert_replica_routing_table, expected)
    torch.testing.assert_close(
        layer.shared_expert_replica_routing_table, eplb_ops.build_expert_replica_routing_table(logical_map, counts, 0)
    )


@pytest.mark.parametrize("scenario", ["phase_match", "phase_mismatch", "window_closed"])
@pytest.mark.parametrize("placement_enabled", [False, True])
@pytest.mark.parametrize("routing_enabled", [False, True])
def test_ta_default_prepare_forward_preserves_tokens_and_records_fresh_load(
    monkeypatch, scenario, placement_enabled, routing_enabled
):
    parallel = SimpleNamespace(
        enable_eplb=True,
        eplb_config=SimpleNamespace(policy="default", communicator="torch_gloo", log_balancedness=False),
    )
    topology = TaElbConfig(
        enabled=True, enable_topology_placement=placement_enabled, enable_topology_routing=routing_enabled
    )
    config = EplbConfig(load_collection_phase="prefill", ta_elb_config=topology)
    controller = controller_module.AscendEPLBController(parallel, torch.device("cpu"), config)
    state = SimpleNamespace(
        uses_custom_load_stats=False,
        should_record_tensor=torch.tensor(False),
        _has_fresh_recorded_load=False,
        _should_record_current_step=MagicMock(return_value=scenario != "window_closed"),
        prepare_forward=MagicMock(),
    )
    factory = MagicMock(return_value=state)
    monkeypatch.setattr(controller_module, "AscendEplbState", factory)
    controller.prepare_load()
    factory.assert_called_once_with(parallel, controller.device, controller.eplb_policy, ta_elb_config=topology)
    controller.set_batch_phase(batch_has_prefill=scenario != "phase_mismatch")
    model_config = object()
    controller.prepare_forward(model_config, 3, None)
    state.prepare_forward.assert_called_once_with(model_config, 3, None)
    state._should_record_current_step.assert_called_once_with(log_stats=False)
    assert bool(state.should_record_tensor) == (scenario == "phase_match")
    assert state._has_fresh_recorded_load == (scenario == "phase_match")


@pytest.mark.parametrize("comm_type", list(MoECommType))
def test_allgather_routes_each_global_token_to_exactly_one_rank(monkeypatch, comm_type):
    logical_map = torch.tensor([[0, 1]])
    counts = torch.tensor([2])
    states = [_layer_state(monkeypatch, rank, 2, logical_map, counts, 1) for rank in range(2)]
    for state in states:
        state.configure_ta_routing(np.array([0, 1]))
        state.refresh_expert_replica_routing_table()
    token_ids = torch.zeros((31, 1), dtype=torch.int32)
    monkeypatch.setattr(patch_fused_moe, "_EXTRA_CTX", SimpleNamespace(moe_comm_type=comm_type))
    monkeypatch.setattr(torch.ops.vllm, "ascend_eplb_map_to_physical", eplb_ops.map_to_physical)

    choices = torch.stack(
        [
            patch_fused_moe._ascend_apply_eplb_mapping(
                SimpleNamespace(eplb_state=state, _validate_eplb_state=lambda: None), token_ids
            )
            for state in states
        ]
    )
    local_execution = choices == torch.arange(2)[:, None, None]
    if comm_type == MoECommType.ALLGATHER:
        torch.testing.assert_close(choices[0], choices[1])
        torch.testing.assert_close(local_execution.sum(dim=0), torch.ones_like(token_ids, dtype=torch.int64))
    else:
        assert torch.all(local_execution)


def test_async_worker_precomputes_and_commit_reuses_routing_storage(monkeypatch):
    old_mapping = torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]])
    new_mapping = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]])
    logical_map, counts = upstream_state.compute_logical_maps(old_mapping, 2)
    layers = [_layer_state(monkeypatch, 0, 2, layer_map, count, 2) for layer_map, count in zip(logical_map, counts)]
    for layer in layers:
        layer.configure_ta_routing(np.array([0, 1]))
        layer.refresh_expert_replica_routing_table()
    routing_table = layers[0].expert_replica_routing_table
    shared_table = layers[0].shared_expert_replica_routing_table
    routing_ptr = routing_table.data_ptr()
    shared_ptr = shared_table.data_ptr()
    old_routing = routing_table.clone()
    old_shared = shared_table.clone()
    model_state = SimpleNamespace(
        communicator=SimpleNamespace(set_stream=MagicMock()),
        physical_to_logical_map=old_mapping,
        logical_to_physical_map=logical_map,
        logical_replica_count=counts,
        model=SimpleNamespace(
            num_moe_layers=2,
            expert_weights=[[object()], [object()]],
            moe_layers=[SimpleNamespace(eplb_state=layer) for layer in layers],
        ),
        expert_buffer=[object()],
        rebalanced=True,
        pending_result=None,
        model_name="model",
    )
    state = AscendEplbState.__new__(AscendEplbState)
    state._ta_elb_config = TaElbConfig(enabled=True)
    state._hixl_session = None
    state.model_states = {"model": model_state}
    cycles = iter([True, False])
    state.wait_for_rearrangement = lambda _stream: next(cycles)
    pending_results = Queue()
    published = Event()
    caller = get_ident()
    pins = []

    def pin_host(tensor):
        assert get_ident() != caller and tensor.device.type == "cpu"
        pins.append(tensor)
        return tensor

    def wait_for_commit(*, stream):
        pending_results.put(model_state.pending_result)
        assert published.wait(_WAIT_TIMEOUT_SECONDS)

    def consumer_ack(_stream):
        assert model_state.pending_result is None
        assert layers[0].expert_replica_routing_table.data_ptr() == routing_ptr
        assert layers[0].shared_expert_replica_routing_table.data_ptr() == shared_ptr
        assert not torch.equal(routing_table, old_routing)
        assert not torch.equal(shared_table, old_shared)
        published.set()

    def original_worker(state, cuda_stream, is_profile=False):
        pytest.fail("Expected the Ascend background worker")

    def original_move(model_state, ep_rank):
        pytest.fail("Expected the Ascend workspace commit")

    monkeypatch.setattr(
        patch_eplb._async_worker,
        "get_eplb_group",
        lambda: SimpleNamespace(device_group=object(), cpu_group=SimpleNamespace(size=lambda: 1)),
    )
    monkeypatch.setattr(patch_eplb._async_worker, "run_rebalance_experts", lambda *_args: new_mapping)
    monkeypatch.setattr(
        patch_eplb._async_worker, "CpuGpuEvent", lambda: SimpleNamespace(wait=wait_for_commit, record=consumer_ack)
    )
    monkeypatch.setattr(patch_eplb._async_worker, "transfer_layer", MagicMock(return_value=object()))
    monkeypatch.setattr(patch_eplb._eplb_state, "move_from_buffer", MagicMock())
    monkeypatch.setattr(torch.distributed, "all_reduce", MagicMock())
    monkeypatch.setattr(patch_eplb, "_pin_host_map", pin_host)
    worker = patch_eplb._wrap_async_worker(original_worker)
    commit = patch_eplb._wrap_move_to_workspace(original_move)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(worker, state, MagicMock())
        try:
            result = pending_results.get(timeout=_WAIT_TIMEOUT_SECONDS)
            assert result.layer_idx == 0
            assert result.new_routing_table is pins[-2]
            assert result.new_shared_routing_table is pins[-1]
            assert len(pins) == 5
            torch.testing.assert_close(layers[0].expert_replica_routing_table, old_routing)
            assert result.new_routing_table.data_ptr() != routing_ptr
            monkeypatch.setattr(
                eplb_state,
                "build_ta_expert_replica_routing_table",
                MagicMock(side_effect=AssertionError("CPU rebuild")),
            )
            monkeypatch.setattr(
                eplb_ops, "build_expert_replica_routing_table", MagicMock(side_effect=AssertionError("CPU rebuild"))
            )
            commit(model_state, 0)
            assert published.is_set()
            torch.testing.assert_close(layers[0].expert_replica_routing_table, result.new_routing_table)
            torch.testing.assert_close(layers[0].shared_expert_replica_routing_table, result.new_shared_routing_table)
            torch.testing.assert_close(model_state.physical_to_logical_map, new_mapping)
        finally:
            published.set()
        future.result(timeout=_WAIT_TIMEOUT_SECONDS)
