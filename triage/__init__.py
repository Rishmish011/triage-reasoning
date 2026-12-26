"""TRIAGE: answer, abstain, or think longer.

Certified stopping and abstention for reasoning models, a novelty gate that sends unfamiliar questions
to a longer budget, and audited online control that keeps the risk in check when the questions change.
"""
from .controller import Decision, TriageController, split
from .data import find_data_dir, load_queries, load_records, save_records

__version__ = "0.1.0"
