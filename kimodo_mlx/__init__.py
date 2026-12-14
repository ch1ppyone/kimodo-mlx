"""Kimodo SOMA 1.2 for Apple Silicon."""

__version__ = "0.1.1"


def __getattr__(name):
    if name == "Pipeline":
        from .pipeline import Pipeline

        return Pipeline
    raise AttributeError(name)
