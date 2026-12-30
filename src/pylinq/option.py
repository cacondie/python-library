from __future__ import annotations

from abc import ABC
from collections.abc import Callable
from typing import Any, Literal

from .result import Err, Ok, Result


class Option[T](ABC):
    value: T

    def is_some(self) -> bool:
        return isinstance(self, Some)

    def is_none(self) -> bool:
        return isinstance(self, None_)

    def unwrap(self) -> T:
        """Returns the value if Some, else raises an exception."""
        if self.is_some():
            return self.value
        raise ValueError("Called unwrap() on None")

    def unwrap_or(self, default: T) -> T:
        """Returns the value if Some, otherwise returns a default."""
        return self.value if isinstance(self, Some) else default

    def unwrap_or_else(self, func: Callable[[], T]) -> T:
        """Returns the value if Some, otherwise calls `func` to get a default."""
        return self.value if isinstance(self, Some) else func()

    def map[U](self, func: Callable[[T], U]) -> Option[U]:
        """Applies a function to the value if Some, otherwise returns NoneOption."""
        return Some(func(self.value)) if isinstance(self, Some) else NoneOption

    def and_then[U](self, func: Callable[[T], Option[U]]) -> Option[U]:
        """Applies a function that returns an Option if Some, otherwise returns NoneOption."""
        return func(self.value) if isinstance(self, Some) else NoneOption

    def ok_or[E](self, error: E) -> Result[T, E]:
        """Converts Some to Ok and NoneOption to Err with the supplied error."""
        if isinstance(self, Some):
            return Ok(self.value)
        return Err(error)


class Some[T](Option[T]):
    def __init__(self, value: T) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"Some({self.value!r})"

    def __eq__(self, other_value: object) -> bool:
        if not isinstance(other_value, Some):
            return False
        return bool(self.value == other_value.value)

    def __hash__(self) -> int:
        return hash(("Some", self.value))


class None_[T](Option[T]):
    def __repr__(self) -> Literal["NoneOption"]:
        return "NoneOption"

    def __str__(self) -> Literal["NoneOption"]:
        return self.__repr__()

    def __eq__(self, value) -> bool:
        return value is None or isinstance(value, None_)

    def __hash__(self) -> int:
        return hash(None)


NoneOption: Option[Any] = None_()
