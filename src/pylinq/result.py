from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .option import Option


class Result[T, E]:
    def is_ok(self) -> bool:
        """Returns True if the operation was successful and false if it wasn't"""
        return isinstance(self, Ok)

    def is_err(self) -> bool:
        """Returns True if the operation resulted in an error and false if it didn't"""
        return isinstance(self, Err)

    def map[U](self, function: Callable[[T], U]) -> Result[U, E]:
        """
        Maps a Result<T, E> to Result<U, E> by applying a function to the contained Ok value.
        Leaves Err values unchanged.
        """
        if isinstance(self, Ok):
            return Ok(function(self._value))
        if isinstance(self, Err):
            return Err(self._error)
        raise AssertionError("Unknown Result Variant")

    def and_then[U](self, function: Callable[[T], Result[U, E]]) -> Result[U, E]:
        """
        Calls `function` for an Ok value; otherwise returns the existing Err.
        """
        if isinstance(self, Ok):
            return function(self._value)
        elif isinstance(self, Err):
            return Err(error=self._error)
        raise AssertionError("Unknown Result Variant")

    def unwrap(self) -> T:
        """Returns the value if it's Ok, otherwise raises an error."""
        if isinstance(self, Ok):
            return self._value
        elif isinstance(self, Err):
            raise TypeError(f"Called unwrap on an error: {self._error}")
        raise AssertionError("Unknown Result variant")

    def unwrap_or(self, default: T) -> T:
        """Returns the value if it's Ok, otherwise returns a default value."""
        if isinstance(self, Ok):
            return self._value
        else:
            return default

    def unwrap_or_else(self, fn: Callable[[E], T]) -> T:
        """
        Returns the contained Ok value if it is successful. If it is an error runs function on error.
        """
        if isinstance(self, Ok):
            return self._value
        elif isinstance(self, Err):
            return fn(self._error)
        raise AssertionError("Unknown Result variant")

    def unwrap_err(self) -> E:
        """Returns the error if it's an Err, otherwise raises an error."""
        if isinstance(self, Ok):
            raise TypeError("Called unwrap_err on an Ok value.")
        elif isinstance(self, Err):
            return self._error
        raise AssertionError("Unknown Result variant")

    def contains(self, value: T) -> bool:
        """
        Returns true if the result is Ok and contains the given value.
        """
        return isinstance(self, Ok) and self._value == value

    def contains_err(self, error: E) -> bool:
        """
        Returns true if the result is Err and contains the given error.
        """
        return isinstance(self, Err) and self._error == error

    def contains_err_type(self, error_type: type[E]) -> bool:
        """Whether this Err contains an error of the supplied type or subtype."""
        return isinstance(self, Err) and isinstance(self._error, error_type)

    def or_else[U](self, function: Callable[[E], Result[T, U]]) -> Result[T, U]:
        """
        Returns a new Ok with the same value, otherwise calls function with the error and returns the result.
        """
        if isinstance(self, Ok):
            return Ok[T, U](self._value)
        else:
            if isinstance(self, Err):
                return function(self._error)
        raise AssertionError("Unknown Result variant")

    def map_err[U](self, function: Callable[[E], U]) -> Result[T, U]:
        """
        Maps a Result<T, E> to Result<T, U> by applying a function to the error value.
        Leaves Ok values unchanged.
        """
        if isinstance(self, Ok):
            return Ok[T, U](self._value)
        elif isinstance(self, Err):
            return Err[T, U](function(self._error))
        raise AssertionError("Unknown Result variant")

    def expect(self, message: str) -> T:
        """
        Returns the contained Ok value or raises an exception with the provided message.
        """
        if isinstance(self, Ok):
            return self._value

        elif isinstance(self, Err):
            raise TypeError(f"{message}: {self._error}")

        raise AssertionError("Unknown Result variant")

    def expect_err(self, msg: str) -> E:
        """
        Returns the contained Err value or raises an exception with the provided message.
        """
        if isinstance(self, Ok):
            raise TypeError(f"{msg}: {self._value}")
        if isinstance(self, Err):
            return self._error

        raise AssertionError("Unknown Result variant")

    def ok(self) -> Option[T]:
        """
        Converts from Result<T, E> to Option<T>, discarding the error.
        """
        from .option import NoneOption, Some  # local import: option.py imports this module

        return Some(self._value) if isinstance(self, Ok) else NoneOption

    def err(self) -> Option[E]:
        """
        Converts from Result<T, E> to Option<E>, discarding the value.
        """
        from .option import NoneOption, Some  # local import: option.py imports this module

        return Some(self._error) if isinstance(self, Err) else NoneOption


class Ok[T, E](Result[T, E]):
    _value: T

    def __init__(self, value: T) -> None:
        self._value = value

    def __repr__(self) -> str:
        return f"Ok(Result(_value: {self._value}))"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Ok) and bool(self._value == other._value)

    def __hash__(self) -> int:
        return hash(("Ok", self._value))


class Err[T, E](Result[T, E]):
    _error: E

    def __init__(self, error: E) -> None:
        self._error = error

    def __repr__(self) -> str:
        return f"Err(Result(_error: {self._error}))"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Err) and bool(self._error == other._error)

    def __hash__(self) -> int:
        return hash(("Err", self._error))
