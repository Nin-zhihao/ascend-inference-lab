"""Carry the real forward mode into the paged MoE layer."""
from contextlib import contextmanager
from contextvars import ContextVar

forward_mode = ContextVar('strata_forward_mode', default=None)


@contextmanager
def observe_forward(mode):
    token = forward_mode.set(mode)
    try:
        yield
    finally:
        forward_mode.reset(token)
