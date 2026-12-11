# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU topology-aware placement and replica routing for EPLB."""

import numpy as np
import torch
from vllm.distributed.eplb.policy import DefaultEplbPolicy

from vllm_ascend.ascend_config import TaElbConfig

EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS = 1024
TA_ROUTING_EXPERT_HASH_STRIDE = 633
TA_PLACEMENT_TOLERANCE = 1e-12
_FLOW_TOLERANCE = 1e-15
_QUOTA_TIE_TOLERANCE = 1e-12
_BITREVERSE_10 = np.array(
    [int(f"{row:010b}"[::-1], 2) for row in range(EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS)], dtype=np.int64
)
_BITREVERSE_10.setflags(write=False)


def resolve_topology_hierarchy(
    num_ranks: int,
    physical_node_ids: np.ndarray | None = None,
    ranks_per_node: int | None = None,
    subnode_group_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, list[np.ndarray]]:
    """Return compact node IDs, optional subnode IDs, and fine-to-coarse levels."""
    if num_ranks < 1:
        raise ValueError("num_ranks must be positive")
    ranks = np.arange(num_ranks, dtype=np.int64)
    cluster = np.zeros(num_ranks, dtype=np.int64)
    if ranks_per_node is not None:
        if ranks_per_node < 1 or num_ranks % ranks_per_node:
            raise ValueError("num_ranks must be divisible by ranks_per_node")
        nodes = ranks // ranks_per_node
    elif physical_node_ids is not None:
        physical_node_ids = np.asarray(physical_node_ids)
        if physical_node_ids.shape != (num_ranks,):
            raise ValueError("physical_node_ids must contain one node ID per rank")
        _, first_rank, inverse = np.unique(physical_node_ids, return_index=True, return_inverse=True)
        nodes = first_rank.argsort().argsort()[inverse]
    else:
        nodes = cluster.copy()

    if subnode_group_size is None:
        return nodes, None, [ranks, nodes, cluster]

    node_sizes = np.bincount(nodes)
    if subnode_group_size < 1 or np.any(node_sizes % subnode_group_size):
        raise ValueError("each node's rank count must be divisible by subnode_group_size")
    subnodes = np.empty_like(nodes)
    offset = 0
    for node, size in enumerate(node_sizes):
        subnodes[nodes == node] = offset + ranks[:size] // subnode_group_size
        offset += size // subnode_group_size
    return nodes, subnodes, [ranks, subnodes, nodes, cluster]


def _tree_waterfill(levels: list[np.ndarray], replica_ranks: np.ndarray) -> np.ndarray:
    """Match remaining source demand and replica capacity at their closest shared domain."""
    num_ranks = len(levels[0])
    num_replicas = len(replica_ranks)
    demand = np.full(num_ranks, 1.0 / num_ranks, dtype=np.float64)
    capacity = np.full(num_replicas, 1.0 / num_replicas, dtype=np.float64)
    flow = np.zeros((num_ranks, num_replicas), dtype=np.float64)
    for level in levels:
        replica_domains = level[replica_ranks]
        for domain in np.unique(replica_domains[capacity > _FLOW_TOLERANCE]):
            source_mask = level == domain
            replica_mask = replica_domains == domain
            source_demand = demand[source_mask]
            replica_capacity = capacity[replica_mask]
            outgoing = source_demand.sum()
            supply = replica_capacity.sum()
            matched = min(outgoing, supply)
            if matched > _FLOW_TOLERANCE:
                flow[np.ix_(source_mask, replica_mask)] += (
                    matched * (source_demand[:, None] / outgoing) * (replica_capacity[None, :] / supply)
                )
                demand[source_mask] = source_demand * ((outgoing - matched) / outgoing)
                capacity[replica_mask] = replica_capacity * ((supply - matched) / supply)
    return flow


def _quantize_routing_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """Use largest remainders, breaking ties at the cutoff by replica index."""
    num_rows = EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
    scaled = num_rows * probabilities
    quotas = np.floor(scaled).astype(np.int64)
    remainder = scaled - quotas
    missing = num_rows - quotas.sum(axis=1, keepdims=True)
    cutoff = np.take_along_axis(np.sort(remainder, axis=1)[:, ::-1], np.maximum(missing - 1, 0), axis=1)
    above_cutoff = remainder > cutoff + _QUOTA_TIE_TOLERANCE
    tied = np.abs(remainder - cutoff) <= _QUOTA_TIE_TOLERANCE
    tie_slots = missing - above_cutoff.sum(axis=1, keepdims=True)
    quotas += (missing > 0) & (above_cutoff | (tied & (np.cumsum(tied, axis=1) <= tie_slots)))
    return quotas


def build_ta_expert_replica_routing_table(
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    ep_rank: int,
    num_ranks: int,
    local_expert_count: int,
    ta_node_ids: np.ndarray,
    ta_subnode_ids: np.ndarray | None = None,
    out_device: torch.device | None = None,
) -> torch.Tensor:
    """Build one source rank's deterministic, locality-aware replica routing table."""
    physical_map = logical_to_physical_map.cpu().numpy()
    replica_counts = logical_replica_count.cpu().numpy()
    if physical_map.ndim != 2 or replica_counts.shape != (physical_map.shape[0],):
        raise ValueError("EPLB routing requires [experts, max_replicas] and [experts] maps")
    if not 0 <= ep_rank < num_ranks or local_expert_count < 1:
        raise ValueError("invalid EPLB rank or local expert count")
    levels = [np.arange(num_ranks)]
    if ta_subnode_ids is not None:
        levels.append(ta_subnode_ids)
    levels.extend((ta_node_ids, np.zeros(num_ranks, dtype=np.int64)))
    if any(level.shape != (num_ranks,) for level in levels):
        raise ValueError("TA-ELB topology levels must contain one domain ID per rank")

    num_rows = EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
    table = np.empty((num_rows, physical_map.shape[0]), dtype=np.int32)
    for expert, count in enumerate(replica_counts):
        if not 1 <= count <= physical_map.shape[1]:
            raise ValueError("EPLB replica count must fit the logical-to-physical map")
        slots = physical_map[expert, :count]
        valid_phys = np.sort(slots[slots >= 0])
        replica_ranks = valid_phys // local_expert_count
        if not valid_phys.size or replica_ranks[-1] >= num_ranks:
            raise ValueError("EPLB replicas must reference valid physical expert slots")
        if valid_phys.size == 1:
            table[:, expert] = valid_phys[0]
            continue
        probabilities = num_ranks * _tree_waterfill(levels, replica_ranks)
        quotas = _quantize_routing_probabilities(probabilities)
        same_quota_ranks = np.all(quotas == quotas[ep_rank], axis=1)
        group_size = np.count_nonzero(same_quota_ranks)
        group_index = np.count_nonzero(same_quota_ranks[:ep_rank])
        buckets = np.repeat(valid_phys.astype(np.int32), quotas[ep_rank])
        phase = group_index * num_rows // group_size + TA_ROUTING_EXPERT_HASH_STRIDE * expert
        table[:, expert] = buckets[(_BITREVERSE_10 + phase) & (num_rows - 1)]

    result = torch.from_numpy(table)
    return result if out_device is None else result.to(out_device)


def compute_expected_cross_domain_traffic(
    rank_expert_ids: np.ndarray,
    domain_ids: np.ndarray,
    expert_loads: np.ndarray | None = None,
) -> float:
    """Return the load-weighted minimum traffic crossing a given domain level."""
    placement = np.asarray(rank_expert_ids)
    domains = np.asarray(domain_ids)
    if placement.ndim != 2 or not placement.size or domains.shape != (placement.shape[0],):
        raise ValueError("placement and domain IDs must have shapes [ranks, slots] and [ranks]")
    if not np.issubdtype(placement.dtype, np.integer) or np.any(placement < 0):
        raise ValueError("placement must contain non-negative integer expert IDs")
    num_experts = int(placement.max()) + 1
    if expert_loads is not None:
        expert_loads = np.asarray(expert_loads)
        if expert_loads.ndim != 1 or len(expert_loads) < num_experts:
            raise ValueError("expert_loads must contain one weight per logical expert")
        num_experts = len(expert_loads)

    _, compact_domains = np.unique(domains, return_inverse=True)
    domain_sizes = np.bincount(compact_domains)
    domain_expert_ids = num_experts * compact_domains[:, None] + placement
    counts = np.bincount(domain_expert_ids.ravel(), minlength=len(domain_sizes) * num_experts).reshape(
        len(domain_sizes), num_experts
    )
    copies = counts.sum(axis=0)
    present = copies > 0
    deficits = np.maximum(0.0, domain_sizes[:, None] / len(domains) - counts[:, present] / copies[present])
    per_expert = deficits.sum(axis=0)
    return float(per_expert.sum() if expert_loads is None else per_expert @ expert_loads[present])


def topology_placement_gain(domain_share: np.ndarray, placed_counts: np.ndarray, copies: int) -> np.ndarray:
    """Amount of a domain's remaining traffic deficit filled by the next replica."""
    return np.clip(domain_share - placed_counts / copies, 0.0, 1.0 / copies)


class TaDefaultEplbPolicy(DefaultEplbPolicy):
    """Use upstream replica counts and spread replicas with capacity-constrained LPT."""

    def __init__(self, ta_elb_config: TaElbConfig) -> None:
        self.ta_elb_config = ta_elb_config
        self._rank_node_ids: np.ndarray | None = None

    def set_rank_node_ids(self, node_ids: np.ndarray) -> None:
        self._rank_node_ids = node_ids

    def rebalance_experts(
        self,
        weight: torch.Tensor,
        num_replicas: int,
        num_groups: int,
        num_nodes: int,
        num_ranks: int,
        old_global_expert_indices: torch.Tensor | None = None,
        *,
        rank_node_ids: np.ndarray | None = None,
        **_kwargs,
    ) -> torch.Tensor:
        config = self.ta_elb_config
        if not config.placement_enabled:
            return super().rebalance_experts(
                weight, num_replicas, num_groups, num_nodes, num_ranks, old_global_expert_indices
            )
        if num_ranks < 1 or num_replicas < 1 or num_replicas % num_ranks:
            raise ValueError("TA-ELB requires equal rank capacity")

        nodes = rank_node_ids if rank_node_ids is not None else self._rank_node_ids
        if nodes is None and num_nodes > 0 and num_ranks % num_nodes == 0:
            nodes = np.arange(num_ranks) // (num_ranks // num_nodes)
        nodes, subnodes, _ = resolve_topology_hierarchy(
            num_ranks, nodes, config.ranks_per_node, config.subnode_group_size
        )
        weights = weight.float().cpu().numpy()
        _, counts = self.replicate_experts(weights, num_replicas)
        slots_per_rank = num_replicas // num_ranks
        placement = np.empty((weights.shape[0], num_replicas), dtype=np.int64)
        for layer, (layer_weights, layer_counts) in enumerate(zip(weights, counts)):
            placement[layer] = _place_default_layer(layer_weights, layer_counts, slots_per_rank, nodes, subnodes)
        if old_global_expert_indices is not None:
            placement = self.preserve_intragpu_slots(placement, num_ranks, old_global_expert_indices.cpu().numpy())
        return torch.from_numpy(placement)


def _place_default_layer(
    weights: np.ndarray,
    copies: np.ndarray,
    slots_per_rank: int,
    nodes: np.ndarray,
    subnodes: np.ndarray | None,
) -> np.ndarray:
    num_ranks = len(nodes)
    base, remaining = np.divmod(copies, num_ranks)
    replica_weights = weights / copies
    base_experts = np.repeat(np.arange(len(copies)), base)
    loads = np.full(num_ranks, replica_weights @ base)
    sizes = np.full(num_ranks, len(base_experts))
    has_remainder = np.zeros((num_ranks, len(copies)), dtype=bool)
    ideal_load = float(weights.sum(dtype=np.float64) / num_ranks)
    node_sizes = np.bincount(nodes)
    node_counts = node_sizes[:, None] * base
    node_shares = node_sizes[nodes] / num_ranks
    if subnodes is not None:
        subnode_sizes = np.bincount(subnodes)
        subnode_counts = subnode_sizes[:, None] * base
        subnode_shares = subnode_sizes[subnodes] / num_ranks

    def update(rank: int, expert: int, delta: int) -> None:
        has_remainder[rank, expert] = delta > 0
        loads[rank] += delta * replica_weights[expert]
        sizes[rank] += delta
        node_counts[nodes[rank], expert] += delta
        if subnodes is not None:
            subnode_counts[subnodes[rank], expert] += delta

    for expert in sorted(np.flatnonzero(remaining), key=lambda e: (-replica_weights[e], e)):
        for _ in range(remaining[expert]):
            open_ranks = sizes < slots_per_rank
            candidates = np.flatnonzero(open_ranks & ~has_remainder[:, expert])
            if candidates.size:
                waterline = max(ideal_load, loads.max())
                excess = loads + replica_weights[expert] - waterline
                excess = np.where(excess > TA_PLACEMENT_TOLERANCE, excess, 0.0)
                node_count = node_counts[nodes, expert]
                node_gain = np.round(topology_placement_gain(node_shares, node_count, copies[expert]), 12)
                if subnodes is None:
                    target = min(candidates, key=lambda r: (excess[r], -node_gain[r], node_count[r], loads[r], r))
                else:
                    subnode_count = subnode_counts[subnodes, expert]
                    subnode_gain = np.round(topology_placement_gain(subnode_shares, subnode_count, copies[expert]), 12)
                    target = min(
                        candidates,
                        key=lambda r: (
                            excess[r],
                            -node_gain[r],
                            -subnode_gain[r],
                            node_count[r],
                            subnode_count[r],
                            loads[r],
                            r,
                        ),
                    )
            else:
                # Every open rank has this expert. A full rank missing it has
                # more remainders and can donate one absent from the open rank.
                receiver = min(np.flatnonzero(open_ranks), key=lambda r: (loads[r], r))

                def swap_key(pair: tuple[int, int], expert=expert, receiver=receiver) -> tuple[float, int, int, int]:
                    donor, moved = pair
                    peak = max(
                        loads[donor] - replica_weights[moved] + replica_weights[expert],
                        loads[receiver] + replica_weights[moved],
                    )
                    node_count_after = (
                        node_counts[nodes[donor], expert]
                        + 1
                        + node_counts[nodes[receiver], moved]
                        + (nodes[receiver] != nodes[donor])
                    )
                    return peak, int(node_count_after), donor, moved

                target, moved = min(
                    (
                        (donor, moved)
                        for donor in np.flatnonzero(~has_remainder[:, expert])
                        for moved in np.flatnonzero(has_remainder[donor] & ~has_remainder[receiver])
                    ),
                    key=swap_key,
                )
                update(target, moved, -1)
                update(receiver, moved, 1)
            update(target, expert, 1)

    return np.concatenate([np.concatenate((base_experts, np.flatnonzero(row))) for row in has_remainder])
