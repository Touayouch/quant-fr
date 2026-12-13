"""Tests métier en français, proches de l'usage en entreprise : cas générés et notation."""

from quant_fr.business.cases import TOOLS, docqa, extraction, fr_amount, long_context, tools
from quant_fr.business.scoring import MAIN_METRIC, SCORERS, parse_tool_call

__all__ = [
    "MAIN_METRIC",
    "SCORERS",
    "TOOLS",
    "docqa",
    "extraction",
    "fr_amount",
    "long_context",
    "parse_tool_call",
    "tools",
]
