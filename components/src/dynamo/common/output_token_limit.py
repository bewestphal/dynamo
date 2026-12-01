# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-side output ceilings, applied after client sampling overrides."""

from dynamo.llm.exceptions import InvalidArgument


def cap_output_tokens(
    max_tokens: int | None,
    limit: int | None,
    min_tokens: int | None = None,
) -> int | None:
    """Preserve smaller budgets and reject a floor incompatible with the ceiling."""
    if limit is None:
        return max_tokens
    capped = limit if max_tokens is None else min(max_tokens, limit)
    if min_tokens is not None and min_tokens > capped:
        raise InvalidArgument(
            f"min_tokens ({min_tokens}) exceeds the effective maximum output tokens ({capped})"
        )
    return capped
