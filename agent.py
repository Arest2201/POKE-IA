"""
Main Agent Submission File (agent.py)
Implements standard agent function signature for Kaggle cabt competition environment.
Includes 100% try/except crash prevention wrapper with first-legal-action fallback.
"""

import sys
import os

# Add root directory to sys.path if running as submission module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from src.search import SearchEngine
    from src.bc_evaluator import BCEvaluator
    SEARCH_ENGINE = SearchEngine(evaluator=BCEvaluator())
except Exception:
    SEARCH_ENGINE = None


def agent(obs_dict: dict) -> list[int]:
    """
    Main agent function called by Kaggle Environment engine every turn.
    Returns: list of 1 integer representing selected option index.
    """
    # Defensive try/except wrapper - UNHANDLED CRASH IS AUTOMATIC DEFEAT
    try:
        if not isinstance(obs_dict, dict):
            return [0]

        # Use search engine if initialized
        if SEARCH_ENGINE is not None:
            return SEARCH_ENGINE.select_action(obs_dict)

        # Fallback 1: Extract options index directly from select
        select_data = obs_dict.get("select", {})
        options = []
        if isinstance(select_data, dict):
            options = select_data.get("options", select_data.get("choices", []))
        elif isinstance(select_data, list):
            options = select_data

        if options and len(options) > 0:
            return [0]

        return [0]

    except Exception as e:
        # Emergency fallback: always return 0 to prevent crash defeat
        return [0]
