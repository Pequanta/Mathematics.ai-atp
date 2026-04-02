from enum import Enum


class Topic(str, Enum):
    "Theorem types for miniF2F types"
    NUMBER_THEORY = "mathd_numbertheory"
    ALGEBRA = "mathd_algebra"
    ALL = ""