# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.distributed.eplb.policy import AbstractEplbPolicy, DefaultEplbPolicy

from vllm_ascend.ascend_config import StairConfig, TaElbConfig
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy
from vllm_ascend.distributed.eplb.policy.ta_elb import TaDefaultEplbPolicy


def create_eplb_policy(
    policy: str, stair_config: StairConfig, ta_elb_config: TaElbConfig | None = None
) -> AbstractEplbPolicy:
    """Create the configured Ascend EPLB policy."""
    if ta_elb_config is not None and ta_elb_config.placement_enabled:
        if policy == "default":
            return TaDefaultEplbPolicy(ta_elb_config)
        if policy == "stair":
            return StairEplbPolicy(stair_config, ta_elb_config=ta_elb_config)
    if policy == "default":
        return DefaultEplbPolicy()
    if policy == "stair":
        return StairEplbPolicy(stair_config)
    raise ValueError(f"Unsupported EPLB policy: {policy!r}")
