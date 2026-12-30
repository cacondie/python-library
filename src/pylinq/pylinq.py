from __future__ import annotations

import asyncio
import functools
import itertools
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator
from typing import Any, cast, overload

from .functional_helpers import (
    filter_concurrent,
    filter_map,
    for_each,
    for_each_concurrent,
    map_concurrent,
)

class PyLinq[T]:
    """
    A LINQ-style wrapper around a list.

    Type parameter naming used by the methods below:
        T: element type of this collection
        U: element type of another collection / result of a selector
        K: key type, V: value type
        GK: group key, IK: inner dictionary key, IV: inner dictionary value
    """

    _items: list[T]

    def __init__(self, iterable: Iterable[T] | None = None) -> None:
        self._items = list(iterable) if iterable is not None else []

    def __add__(self, other: Iterable[T]) -> PyLinq[T]:
        return self.concat(other)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __contains__(self, item: T) -> bool:
        return self.contains(item)

    def __delitem__(self, index: int | slice) -> None:
        del self._items[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PyLinq):
            return self._items == other._items
        elif isinstance(other, list):
            return self._items == other
        return NotImplemented

    @overload
    def __getitem__(self, index: int) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> PyLinq[T]: ...

    def __getitem__(self, index: int | slice) -> T | PyLinq[T]:
        if isinstance(index, slice):
            return PyLinq(self._items[index])
        elif isinstance(index, int):
            return self._items[index]
        raise TypeError("The index passed in must be an integer or a slice")

    def __iter__(self) -> Iterator[T]:
        return iter(self._items)

    def __iadd__(self, other: Iterable[T]) -> PyLinq[T]:
        self._extend_items(other)
        return self

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"PyLinq({self._items!r})"

    def __setitem__(self, index: int | slice, value: T | Iterable[T]) -> None:
        if isinstance(index, slice):
            if not isinstance(value, Iterable):
                raise TypeError("Can only assign an iterable to a slice")
            self._items[index] = value
        else:
            self._items[index] = cast(T, value)

    def __str__(self) -> str:
        return str(self._items)

    def add(self, item: T) -> PyLinq[T]:
        """Add an item to the list"""
        return self.append(item)

    def aggregate[U](self, initial: U, func: Callable[[U, T], U]) -> U:
        """Aggregate elements using a function. A wrapper around the 'reduce' function"""
        return self.reduce(initial, func)

    def all(self, predicate: Callable[[T], bool]) -> bool:
        """Whether all elements satisfy the predicate."""
        return all(predicate(item) for item in self._items)

    def any(self, predicate: Callable[[T], bool] | None = None) -> bool:
        """Whether any element satisfies the predicate, or any element exists if no predicate."""
        if predicate is None:
            return len(self._items) > 0
        return any(predicate(item) for item in self._items)

    def append(self, item: T) -> PyLinq[T]:
        """Append an item to the list (in place) and return this instance for chaining."""
        self._items.append(item)
        return self

    def average(self, selector: Callable[[T], int | float] | None = None) -> float:
        """Average of elements, optionally using a selector."""
        if not self._items:
            raise ValueError("Cannot compute average of empty sequence")
        if selector:
            values = [selector(item) for item in self._items]
            return sum(values) / len(values)
        return sum(self._items) / len(self._items)  # type: ignore

    def chunk(self, number_of_items_in_groups: int) -> PyLinq[PyLinq[T]]:
        """Split current collection into chunks of x number of records"""
        if number_of_items_in_groups <= 0:
            raise ValueError("Chunk size must be positive")
        main_group = []
        sub_group = []
        for item in self._items:
            sub_group.append(item)
            if len(sub_group) >= number_of_items_in_groups:
                main_group.append(PyLinq(sub_group.copy()))
                sub_group.clear()

        if sub_group:
            main_group.append(PyLinq(sub_group))
        return PyLinq(main_group)

    def clear(self) -> None:
        """Clear the list"""
        self._items.clear()

    def concat(self, other: Iterable[T]) -> PyLinq[T]:
        """Concatenate with another iterable."""
        return PyLinq(itertools.chain(self._items, other))

    def contains(self, value: T) -> bool:
        """Whether the sequence contains the value."""
        return value in self._items

    def copy(self) -> PyLinq[T]:
        """Copy the list"""
        return PyLinq(self._items.copy())

    def count(self) -> int:
        return len(self._items)

    def count_value(self, value: T) -> int:
        """Count occurrences of a specific value in the collection."""
        return self._items.count(value)

    def count_values(self, case_sensitive: bool = True) -> dict[Any, int]:
        """
        Count occurrences of each unique value in the collection.
        With case_sensitive=False, strings are counted (and keyed) by their lowercase form.
        """
        counts: dict[Any, int] = defaultdict(int)

        if not case_sensitive:
            for item in self._items:
                # If it's a string, convert to lowercase; otherwise keep as is
                if isinstance(item, str):
                    counts[item.lower()] += 1
                else:
                    counts[item] += 1
        else:
            for item in self._items:
                counts[item] += 1

        return dict(counts)

    def distinct(self, key_selector: Callable[[T], Any] | None = None) -> PyLinq[T]:
        """Return distinct elements, optionally using a key selector."""
        if key_selector is None:
            seen = set()
            result = []
            for item in self._items:
                if item not in seen:
                    seen.add(item)
                    result.append(item)
            return PyLinq(result)
        else:
            seen = set()
            result = []
            for item in self._items:
                key = key_selector(item)
                if key not in seen:
                    seen.add(key)
                    result.append(item)
            return PyLinq(result)

    def element_at(self, index: int) -> T:
        """Element at the specified index."""
        if 0 <= index < len(self._items):
            return self._items[index]
        raise IndexError(f"Index {index} out of range")

    def element_at_or_default(self, index: int, default: T) -> T:
        """Element at the specified index, or default if out of range."""
        if 0 <= index < len(self._items):
            return self._items[index]
        return default

    def except_for(self, other: Iterable[T]) -> PyLinq[T]:
        """Return the distinct elements from this sequence that aren't in the other sequence (LINQ's Except)."""
        other_set = set(other)
        return PyLinq([item for item in self._items if item not in other_set]).distinct()

    def extend(self, other: Iterable[T]) -> PyLinq[T]:
        """
        Extend this collection in place (like list.extend) and return a new PyLinq
        holding the combined items, so the chain can continue.

        Because the returned PyLinq is a separate object, methods chained off it
        that mutate (append, insert, remove, ...) don't affect this collection.
        """
        self._extend_items(other)
        return PyLinq(self._items)

    def _extend_items(self, other: Iterable[T]) -> None:
        # Hand list.extend the underlying list of another PyLinq: list.extend copes with
        # being given its own list (p.extend(p)), but iterating a PyLinq over itself while
        # appending to it would never end.
        self._items.extend(other._items if isinstance(other, PyLinq) else other)

    def filter(self, predicate: Callable[[T], bool]) -> PyLinq[T]:
        return PyLinq(filter(predicate, self._items))

    def filter_then_map[U](self, predicate: Callable[[T], bool], selector: Callable[[T], U]) -> PyLinq[U]:
        return PyLinq(filter_map(predicate, selector, self._items))

    def filter_concurrent(self, predicate: Callable[[T], bool], max_workers: int | None = None) -> PyLinq[T]:
        return PyLinq(filter_concurrent(predicate, self._items, max_workers))

    def first(self, predicate: Callable[[T], bool] | None = None) -> T:
        """
        First element matching predicate, or first element if no predicate.

        Raises:
            ValueError: If the sequence is empty or no element satisfies the predicate.
        """
        if not self._items:
            raise ValueError("Sequence contains no elements")
        if predicate is None:
            return self._items[0]
        for item in self._items:
            if predicate(item):
                return item
        raise ValueError("No element satisfies the condition")

    def first_or_default(self, default: T | None = None, predicate: Callable[[T], bool] | None = None) -> T | None:
        """First element matching predicate, or default if none found."""
        if not self._items:
            return default
        if predicate is None:
            return self._items[0]
        for item in self._items:
            if predicate(item):
                return item
        return default

    def flatten[U](self: Iterable[Iterable[U]]) -> PyLinq[U]:
        """Flatten one level of nested iterables into a new collection, preserving order."""
        return PyLinq(itertools.chain.from_iterable(self))

    def for_each(self, action: Callable[[T], None]) -> None:
        """Perform an action on each element."""
        for_each(action, self._items)

    def for_each_expanded[U](self, expander: Callable[[T], Iterable[U]], action: Callable[[T, U], None]) -> None:
        """
        For each element in the collection, expands it into a sequence of sub-elements
        and performs an action on each (original_element, sub_element) pair.

        Args:
            expander: A function that takes an element of type T and returns an
                      iterable of elements of type U.
            action: A function that takes an element of type T (original_element)
                    and an element of type U (sub_element) and performs an action.
        """
        for item_t in self._items:
            expanded_items_u = expander(item_t)
            # Ensure expander actually returns an iterable, not None, if no sub-items
            if expanded_items_u:
                for item_u in expanded_items_u:
                    action(item_t, item_u)

    def for_each_concurrent(self, action: Callable[[T], None], max_workers: int | None = None) -> None:
        for_each_concurrent(action, self._items, max_workers)

    def index(self, item: T) -> int:
        """Return the index of the first occurrence of the item."""
        try:
            return self._items.index(item)
        except ValueError:
            return -1

    def insert(self, index: int, item: T) -> PyLinq[T]:
        """Insert an item at the specified index."""
        self._items.insert(index, item)
        return self

    def inner_join[U, K, V](self, inner: Iterable[U], outer_key_selector: Callable[[T], K], inner_key_selector: Callable[[U], K], result_selector: Callable[[T, U], V]) -> PyLinq[V]:
        """Inner join with another sequence."""
        inner_dict = defaultdict(list)
        for item in inner:
            key = inner_key_selector(item)
            inner_dict[key].append(item)

        result = []
        for outer_item in self._items:
            outer_key = outer_key_selector(outer_item)
            if outer_key in inner_dict:
                for inner_item in inner_dict[outer_key]:
                    result.append(result_selector(outer_item, inner_item))

        return PyLinq(result)

    def intersect(self, other: Iterable[T]) -> PyLinq[T]:
        """Return the distinct elements that exist in both sequences, in this sequence's order."""
        other_set = set(other)
        return PyLinq([item for item in self._items if item in other_set]).distinct()

    def join(self, separator: str) -> str:
        """
        Joins the elements in the sequence using the specified separator.
        Each element is converted to a string before joining.

        Args:
            separator: The string to use as a separator

        Returns:
            A string of all elements joined with the separator
        """
        return separator.join(str(item) for item in self._items)

    def group_by[K](self, key_selector: Callable[[T], K]) -> PyLinq[tuple[K, PyLinq[T]]]:
        """Group elements by key."""
        groups: dict[K, list[T]] = defaultdict(list)
        for item in self._items:
            key = key_selector(item)
            groups[key].append(item)
        return PyLinq([(key, PyLinq(items)) for key, items in groups.items()])

    def last(self, predicate: Callable[[T], bool] | None = None) -> T:
        """
        Last element matching predicate, or last element if no predicate.

        Raises:
            ValueError: If the sequence is empty or no element satisfies the predicate.
        """
        if not self._items:
            raise ValueError("Sequence contains no elements")
        if predicate is None:
            return self._items[-1]
        for item in reversed(self._items):
            if predicate(item):
                return item
        raise ValueError("No element satisfies the condition")

    def last_or_default(self, default: T, predicate: Callable[[T], bool] | None = None) -> T:
        """Last element matching predicate, or default if none found."""
        if not self._items:
            return default
        if predicate is None:
            return self._items[-1]
        for item in reversed(self._items):
            if predicate(item):
                return item
        return default

    def map[U](self, selector: Callable[[T], U]) -> PyLinq[U]:
        return PyLinq(map(selector, self._items))

    def map_concurrent[U](self, selector: Callable[[T], U], max_workers: int | None = None) -> PyLinq[U]:
        return PyLinq(map_concurrent(selector, self._items, max_workers))

    async def map_concurrent_async[U](self, selector: Callable[[T], Awaitable[U]], max_concurrency: int | None = None) -> PyLinq[U]:
        """Apply an async selector concurrently, preserving the input order."""
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be greater than zero")

        if max_concurrency is None:
            results = await asyncio.gather(*(selector(item) for item in self._items))
        else:
            semaphore = asyncio.Semaphore(max_concurrency)

            async def apply(item: T) -> U:
                async with semaphore:
                    return await selector(item)

            results = await asyncio.gather(*(apply(item) for item in self._items))

        return PyLinq(results)

    def max(self, selector: Callable[[T], Any] | None = None) -> T:
        """Maximum element, optionally using a selector."""
        if not self._items:
            raise ValueError("Cannot determine maximum of empty sequence")
        if selector:
            return max(self._items, key=selector)
        return max(self._items)  # type: ignore

    def min(self, selector: Callable[[T], Any] | None = None) -> T:
        """Minimum element, optionally using a selector."""
        if not self._items:
            raise ValueError("Cannot determine minimum of empty sequence")
        if selector:
            return min(self._items, key=selector)
        return min(self._items)  # type: ignore

    def missing_from(self, other: Iterable[T]) -> PyLinq[T]:
        """Return elements from this sequence that aren't in the other sequence."""
        return self.except_for(other)

    def order_by(self, key_selector: Callable[[T], Any] | None = None) -> PyLinq[T]:
        """Sorts the objects by the key"""
        return self.sort(key_selector)

    def order_by_descending(self, key_selector: Callable[[T], Any] | None = None) -> PyLinq[T]:
        """Sorts the objects by the key in reverse order"""
        return PyLinq(sorted(self._items, key=key_selector, reverse=True))  # type: ignore

    def pop(self) -> T:
        """Remove the last item from the list and return it"""
        return self._items.pop()

    def prepend(self, item: T) -> PyLinq[T]:
        """Add an item to the start of the collection"""
        self._items.insert(0, item)
        return self

    def reduce[U](self, initial: U, func: Callable[[U, T], U]) -> U:
        return functools.reduce(func, self._items, initial)

    def remove(self, item: T) -> PyLinq[T]:
        """Remove the first occurrence of the item"""
        self._items.remove(item)
        return self

    def reverse(self) -> PyLinq[T]:
        """Reverse the list"""
        return PyLinq(self._items[::-1])

    def select[U](self, selector: Callable[[T], U]) -> PyLinq[U]:
        return self.map(selector)

    @overload
    def select_many[U](self, collection_selector: Callable[[T], Iterable[U]]) -> PyLinq[U]: ...

    @overload
    def select_many[U, V](self, collection_selector: Callable[[T], Iterable[U]], result_selector: Callable[[T, U], V]) -> PyLinq[V]: ...

    def select_many(self, collection_selector: Callable[[T], Iterable[Any]], result_selector: Callable[[T, Any], Any] | None = None) -> PyLinq[Any]:
        """
        Projects each element of a sequence to an iterable and flattens
        the resulting sequences into one sequence.
        An optional result_selector can transform pairs of (original_element, sub_element)
        into the final elements of the sequence.

        Args:
            collection_selector: A transform function to apply to each element,
                                    which returns a collection of sub-elements.
            result_selector: An optional transform function to apply to each original
                                element and each of its generated sub-elements.
                                If provided, the output of this function becomes an
                                element in the resulting sequence.

        Returns:
            A PyLinq sequence whose elements are the result of invoking the
            one-to-many transform function on each element of the input sequence,
            optionally transformed by the result_selector.
        """
        if result_selector is None:
            return PyLinq(itertools.chain.from_iterable(collection_selector(item) for item in self._items))
        else:
            final_results = []
            for item_t in self._items:
                expanded_items_u = collection_selector(item_t)  # expanded_items_u is Iterable[U]
                if expanded_items_u:
                    for item_u in expanded_items_u:
                        element_result = result_selector(item_t, item_u)
                        final_results.append(element_result)
            return PyLinq(final_results)

    def sequence_equal(self, other: Iterable[T]) -> bool:
        """Whether this sequence equals another sequence."""
        other_list = list(other)
        if len(self._items) != len(other_list):
            return False
        return all(a == b for a, b in zip(self._items, other_list))

    def single(self, predicate: Callable[[T], bool] | None = None) -> T:
        """
        The only element that matches the predicate, or the only element if no predicate.

        Raises:
            ValueError: If the sequence is empty, no element satisfies the predicate,
                        or more than one element does.
        """
        matches = self._matches(predicate)
        if len(matches) == 1:
            return matches[0]
        if not self._items:
            raise ValueError("Sequence contains no elements")
        if predicate is None:
            raise ValueError("Sequence contains more than one element")
        if not matches:
            raise ValueError("No element satisfies the condition")
        raise ValueError("More than one element satisfies the condition")

    def single_or_default(self, default: T | None = None, predicate: Callable[[T], bool] | None = None) -> T | None:
        """
        The only element that matches the predicate (or the only element if no predicate),
        otherwise default when there are zero or several. Errors raised by the predicate propagate.
        """
        matches = self._matches(predicate)
        return matches[0] if len(matches) == 1 else default

    def _matches(self, predicate: Callable[[T], bool] | None, limit: int = 2) -> list[T]:
        """Up to `limit` elements satisfying the predicate (all elements if no predicate)."""
        candidates = self._items if predicate is None else (item for item in self._items if predicate(item))
        return list(itertools.islice(candidates, limit))

    def skip(self, count: int) -> PyLinq[T]:
        """Skip the specified number of elements."""
        return PyLinq(self._items[count:])

    def skip_while(self, predicate: Callable[[T], bool]) -> PyLinq[T]:
        """Skip elements while the predicate is true, then take the rest."""
        for i, item in enumerate(self._items):
            if not predicate(item):
                return PyLinq(self._items[i:])
        return PyLinq([])

    def sort(self, key_selector: Callable[[T], Any] | None = None) -> PyLinq[T]:
        """Sorts the objects by the key"""
        return PyLinq(sorted(self._items, key=key_selector))  # type: ignore

    def sum(self, selector: Callable[[T], int | float] | None = None) -> int | float:
        """Sum of elements, optionally using a selector."""
        if selector:
            return sum(selector(item) for item in self._items)
        return sum(self._items)  # type: ignore

    def take(self, count: int) -> PyLinq[T]:
        """Take `count` number of items and form new object with those items"""
        return PyLinq(self._items[:count])

    def take_while(self, predicate: Callable[[T], bool]) -> PyLinq[T]:
        """Take elements while the predicate is true, then stop."""
        result = []
        for item in self._items:
            if predicate(item):
                result.append(item)
            else:
                break
        return PyLinq(result)

    @overload
    def to_dict[K](self, key_selector: Callable[[T], K]) -> dict[K, T]: ...

    @overload
    def to_dict[K, V](self, key_selector: Callable[[T], K], value_selector: Callable[[T], V]) -> dict[K, V]: ...

    def to_dict[K, V](self, key_selector: Callable[[T], K], value_selector: Callable[[T], V] | None = None) -> dict[K, Any]:
        """Convert to a Python dictionary."""
        if value_selector:
            return {key_selector(item): value_selector(item) for item in self._items}
        return {key_selector(item): item for item in self._items}

    @overload
    def to_grouped_dictionary[GK, IK](self, group_key_selector: Callable[[T], GK], inner_key_selector: Callable[[T], IK]) -> dict[GK, dict[IK, T]]: ...

    @overload
    def to_grouped_dictionary[GK, IK, IV](self, group_key_selector: Callable[[T], GK], inner_key_selector: Callable[[T], IK], inner_value_selector: Callable[[T], IV]) -> dict[GK, dict[IK, IV]]: ...

    def to_grouped_dictionary[GK, IK, IV](self, group_key_selector: Callable[[T], GK], inner_key_selector: Callable[[T], IK], inner_value_selector: Callable[[T], IV] | None = None) -> dict[GK, dict[IK, Any]]:
        """
        Groups elements by a key and then transforms each group into a dictionary.

        This method first groups the elements of the PyLinq collection based on the
        `group_key_selector`. Then, for each group, it creates a dictionary where
        keys are derived using `inner_key_selector` and values are derived using
        `inner_value_selector` from the items within that group. If
        `inner_value_selector` is not provided, the item itself becomes the value.

        Args:
            group_key_selector: A function to extract the grouping key from an element.
            inner_key_selector: A function to extract the key for the inner dictionary
                                from an element within a group.
            inner_value_selector: An optional function to extract the value for the
                                  inner dictionary from an element within a group.
                                  If None, the element itself is used as the value.

        Returns:
            A dictionary where keys are the group keys, and values are dictionaries
            representing each group.
        """
        grouped_data = self.group_by(group_key_selector)
        result_dictionary: dict[GK, dict[IK, Any]] = {}

        for group_key, group_items_pylinq in grouped_data:
            inner_dict: dict[IK, Any]
            if inner_value_selector is not None:
                inner_dict = group_items_pylinq.to_dict(key_selector=inner_key_selector, value_selector=inner_value_selector)
            else:
                inner_dict = group_items_pylinq.to_dict(key_selector=inner_key_selector)
            result_dictionary[group_key] = inner_dict

        return result_dictionary

    def to_list(self) -> list[T]:
        """Convert to a list of items"""
        return self._items.copy()

    def to_tuple(self) -> tuple[T, ...]:
        """Convert to a tuple of items"""
        return tuple(self._items)

    def to_pyarrow_array(self, **kwargs: Any) -> Any:
        """
        Converts the PyLinq collection to a pyarrow Array.

        Requires the 'pyarrow' library to be installed.

        Args:
            **kwargs: Additional keyword arguments passed directly to
                      pyarrow.array(). Common arguments include 'type'
                      to specify the pyarrow data type.
                      Example: to_pyarrow_array(type=pyarrow.int64())

        Returns:
            A pyarrow.Array instance.

        Raises:
            ImportError: If the 'pyarrow' library is not installed.
            pyarrow.lib.ArrowTypeError: If conversion fails due to incompatible data or type specification.
        """
        if not self._items:
            raise ValueError("Cannot convert empty sequence to pyarrow Array")
        try:
            import pyarrow as pa  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # optional dependency
        except ImportError:
            raise ImportError("The 'to_pyarrow_array' method requires the 'pyarrow' library. Please install it using 'pip install pyarrow'.") from None
        # Conversion errors (e.g. pyarrow.lib.ArrowTypeError) propagate unchanged, as documented above.
        return pa.array(self._items, **kwargs)

    def to_set(self) -> set[T]:
        """Convert to a set of items"""
        return set(self._items)

    def transpose(self) -> PyLinq[PyLinq[T]]:
        """
        Transposes rows (inner iterables) from the collection into columns.

        Assumes that the PyLinq object contains an iterable of iterables (e.g., list of tuples).
        If inner iterables have different lengths, the transpose operation stops at the
        shortest one (standard `zip` behavior).

        Example:
            PyLinq([(1, 'a'), (2, 'b'), (3, 'c')]).transpose()
            # Returns: [[1, 2, 3], ['a', 'b', 'c']]

        Returns:
            A PyLinq where each inner PyLinq represents a column from the original data.

        Raises:
            TypeError: If the items within the PyLinq object are not iterable themselves.
        """
        if not self._items:
            return PyLinq([])  # Transpose of empty is empty

        try:
            transposed_columns = [PyLinq(column_tuple) for column_tuple in zip(*self._items)]
            return PyLinq(transposed_columns)
        except TypeError as e:
            raise TypeError("Items in the PyLinq object must be iterable for transpose operation.") from e
        except Exception as e:
            raise RuntimeError(f"An unexpected error occurred during transpose: {e}") from e

    def union(self, other: Iterable[T]) -> PyLinq[T]:
        """Return the distinct elements of both sequences, preserving order (LINQ's Union)."""
        return self.concat(other).distinct()

    def where(self, predicate: Callable[[T], bool]) -> PyLinq[T]:
        return self.filter(predicate)

    def zip[U](self, other: Iterable[U]) -> PyLinq[tuple[T, U]]:
        return PyLinq(zip(self._items, other))
