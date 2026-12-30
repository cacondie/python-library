from __future__ import annotations

import itertools
import multiprocessing
import time
from collections.abc import Awaitable, Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any


def map_to_list[T, U](selector: Callable[[T], U], collection: Iterable[T]) -> list[U]:
    return list(map(selector, collection))


def filter_map[T, U](filter_function: Callable[[T], bool], map_function: Callable[[T], U], iterable: Iterable[T]) -> Iterator[U]:
    for item in iterable:
        if filter_function(item):
            yield map_function(item)


def filter_concurrent[T](predicate: Callable[[T], bool], collection: Iterable[T], max_number_of_workers: int | None = None) -> list[T]:
    """
    Filters a collection based on a predicate function applied concurrently.
    Best functions that have some sort of waiting (like IO or network calls).
    Returns a list of items for which the predicate returned True, in original order.
    """
    if max_number_of_workers is None:
        max_number_of_workers = multiprocessing.cpu_count()

    # Convert to list to safely handle generators and check for emptiness
    collection_list = list(collection)
    if not collection_list:
        return []

    with ThreadPoolExecutor(max_workers=max_number_of_workers) as pool:
        # Pass the materialized list to pool.map
        boolean_results = list(pool.map(predicate, collection_list))

    # Use the materialized list for zipping as well
    return [item for item, keep in zip(collection_list, boolean_results) if keep]


def for_each[T](action: Callable[[T], None], collection: Iterable[T]) -> None:
    for item in collection:
        action(item)


async def for_each_async[T](action: Callable[[T], Awaitable[None]], collection: Iterable[T]) -> None:
    for item in collection:
        await action(item)


def for_each_expanded[T, U](expander: Callable[[T], Iterable[U]], action: Callable[[T, U], None], collection: Iterable[T]) -> None:
    """
    For each element in the collection, expands it into a sequence of sub-elements
    and performs an action on each (original_element, sub_element) pair.

    Args:
        expander: A function that takes an element of type T and returns an
                    iterable of elements of type U.
        action: A function that takes an element of type T (original_element)
                and an element of type U (sub_element) and performs an action.
    """
    for item_t in collection:
        expanded_items_u = expander(item_t)
        # Ensure expander actually returns an iterable, not None, if no sub-items
        if expanded_items_u:
            for item_u in expanded_items_u:
                action(item_t, item_u)


def for_each_expanded_multiple_actions[T, U](expander: Callable[[T], Iterable[U]], actions: Iterable[Callable[[T, U], None]], collection: Iterable[T]) -> None:
    """
    For each element in the collection, expands it into a sequence of sub-elements
    and performs an action on each (original_element, sub_element) pair.

    Args:
        expander: A function that takes an element of type T and returns an
                    iterable of elements of type U.
        actions: An Iterable of functions that takes an element of type T (original_element)
                and an element of type U (sub_element) and performs an action.
        collection: The collection of elements to process.
    """
    for item_t in collection:
        expanded_items_u = expander(item_t)
        # Ensure expander actually returns an iterable, not None, if no sub-items
        if expanded_items_u:
            for item_u in expanded_items_u:
                for action in actions:
                    action(item_t, item_u)


def for_each_concurrent[T](action: Callable[[T], None], collection: Iterable[T], max_number_of_workers: int | None = None) -> None:
    """
    Applies an action to each item in a collection concurrently.
    Best actions that have some sort of waiting (like IO or network calls).
    """
    map_concurrent(action, collection, max_number_of_workers)


def map_concurrent[T, U](map_function: Callable[[T], U], collection: Iterable[T], max_number_of_workers: int | None = None) -> list[U]:
    """
    Applies a transformation function to each item in a collection concurrently.
    Best functions that have some sort of waiting (like IO or network calls).
    Returns a list of the transformed items in the original order.
    """
    if max_number_of_workers is None:
        max_number_of_workers = multiprocessing.cpu_count()

    with ThreadPoolExecutor(max_workers=max_number_of_workers) as pool:
        return list(pool.map(map_function, collection))


def select_many[T, U](expander: Callable[[T], Iterable[U]], collection: Iterable[T]) -> Iterator[U]:
    """
    Applies an expander function to each element of a collection,
    where the expander returns an iterable, and then flattens (chains) the
    resulting iterables into a single iterator.
    Equivalent to LINQ's SelectMany(expander) or flatMap in other languages.

    Args:
        expander: A function that takes an element of type T and returns an
                  iterable of elements of type U.
        collection: The input collection of elements of type T.

    Returns:
        An iterator yielding elements of type U.
    """
    # You can also write:
    # for item_t in collection:
    #     expanded_items_u = expander(item_t)
    #     if expanded_items_u:
    #         yield from expanded_items_u
    return itertools.chain.from_iterable(map(expander, collection))


def select_many_and_map[T, U, V](expander: Callable[[T], Iterable[U]], mapper: Callable[[T, U], V], collection: Iterable[T]) -> Iterator[V]:
    for item_t, item_u in _expand_item_pairs(collection, expander):
        yield mapper(item_t, item_u)


def select_many_and_map_sub_elements[T, U, V](collection: Iterable[T], expander: Callable[[T], Iterable[U]], sub_element_mapper: Callable[[U], V]) -> Iterator[V]:
    for _, item_u in _expand_item_pairs(collection, expander):  # item_t is ignored here
        yield sub_element_mapper(item_u)


def _expand_item_pairs[T, U](collection: Iterable[T], expander: Callable[[T], Iterable[U]]) -> Iterator[tuple[T, U]]:
    for item_t in collection:
        expanded_items_u = expander(item_t)
        if expanded_items_u:  # Ensure expander actually returns an iterable
            for item_u in expanded_items_u:
                yield (item_t, item_u)


def time_function(func: Callable, *args, **kwargs) -> tuple[object, float]:
    """
    A simple function that measures the execution time of another function.
    """
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    duration = end_time - start_time
    print(f"Function '{func.__name__}' took {duration:.4f} seconds to run.")
    return (result, duration)


class Pipe:
    def __init__(self, value: Any) -> None:
        self._value = value

    def then(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Pipe:
        return Pipe(func(self._value, *args, **kwargs))

    @property
    def value(self):
        return self._value
