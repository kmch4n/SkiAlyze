"""Expected failures of SkiAlyze runs and their CLI exit codes.

Contract: docs/spec/output-and-failure-semantics.md §3.2 (Issue #24).
``run.py`` exits with ``exit_code`` without a traceback, because the cause
is logged where the error is raised.
"""


class SkiAlyzeError(RuntimeError):
    """Base class for expected, reported run failures."""

    exit_code: int = 1


class ConfigurationError(SkiAlyzeError):
    """A configuration value that would be used is invalid (Issue #26)."""


class InputError(SkiAlyzeError):
    """The input is missing, unreadable or has invalid metadata."""


class ComparisonInputError(InputError, ValueError):
    """``compare()`` cannot use its input (Issue #73).

    Also a ``ValueError`` so callers that caught the former type keep working.
    """


class MissingComparisonInputError(ComparisonInputError, FileNotFoundError):
    """The comparison input file does not exist (Issue #73)."""


class UnsupportedModeError(SkiAlyzeError):
    """The selected backend cannot run the requested processing mode."""


class OutputError(SkiAlyzeError):
    """An expected output file could not be written."""


class VideoOutputError(OutputError):
    """The annotated video could not be produced (Issue #17)."""


class ProcessingInterrupted(SkiAlyzeError):
    """The user stopped a video run (GUI ``q`` or Ctrl+C)."""

    exit_code = 130
