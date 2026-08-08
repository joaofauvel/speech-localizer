"""Lazy model backend contracts."""

from collections.abc import Callable
from typing import TypeAlias

ModelLoader: TypeAlias = Callable[[str], tuple[object, object]]
