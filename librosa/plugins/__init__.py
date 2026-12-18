#!/usr/bin/env python
"""Declarative plugin discovery, specifications, and loading for librosa."""

import lazy_loader as lazy

__getattr__, __dir__, __all__ = lazy.attach_stub(__name__, __file__)
