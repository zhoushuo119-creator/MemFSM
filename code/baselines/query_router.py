#!/usr/bin/env python3
"""
Shared utilities for Memory State Machine + Query-Conditioned Routing experiments.
"""
import re


TEMPORAL_KEYWORDS = ["when", "what time", "how long ago", "first time", "last time",
                      "什么时候", "多久前", "第一次", "上次", "before", "after",
                      "earlier", "later", "之前", "之后"]
HISTORICAL_KEYWORDS = ["previously", "used to", "originally", "formerly",
                        "以前", "原来", "过去", "曾经", "最开始", "最初"]
CURRENT_KEYWORDS = ["now", "current", "currently", "present", "latest",
                    "现在", "当前", "目前", "最新"]


def route_query(query):
    q = (query or "").lower()
    for kw in TEMPORAL_KEYWORDS:
        if kw in q:
            return "TEMPORAL_REASONING"
    for kw in HISTORICAL_KEYWORDS:
        if kw in q:
            return "HISTORICAL"
    for kw in CURRENT_KEYWORDS:
        if kw in q:
            return "CURRENT_STATE"
    return "CURRENT_STATE"  # default


def archived_allowed(query_type):
    """Return True if ARCHIVED memories should be visible for this query."""
    return query_type in ("HISTORICAL", "TEMPORAL_REASONING")
