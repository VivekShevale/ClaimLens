from enum import Enum


class ClaimLabel(str, Enum):
    """Classes the claim filter predicts, in model output order."""

    NON_FACTUAL = "non-factual"
    UNIMPORTANT = "unimportant"
    CHECK_WORTHY = "check-worthy"


class DataSplit(str, Enum):
    """Dataset split a row belongs to."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class FeverLabel(str, Enum):
    """FEVER verdicts, in NLI model output order."""

    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    NOT_ENOUGH_INFO = "NOT ENOUGH INFO"


class LogLevel(str, Enum):
    """Logging levels allowed in LOG_LEVEL."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class Ct22Subtask(str, Enum):
    """CheckThat! 2022 Task 1 English subtasks we use."""

    CLAIM = "claim"
    CHECKWORTHY = "checkworthy"


class EvidenceSource(str, Enum):
    """Where evidence passages are searched for."""

    WIKIPEDIA = "wikipedia"
    WEB = "web"


class Verdict(str, Enum):
    """Final verdict on a claim after weighing all evidence."""

    SUPPORTED = "supported"
    REFUTED = "refuted"
    CONFLICTING = "conflicting"
    NOT_ENOUGH_EVIDENCE = "not enough evidence"
    NOT_CHECKED = "could not be checked"
