import asyncio
import sys
import types
from unittest import TestCase
from unittest import mock
import threading
import time
from pylinq.pylinq import PyLinq


class PyLinqTests(TestCase):
    def test_basics(self):
        sut = PyLinq(list(range(10))) \
                            .add(10) \
                            .map(lambda i: i-1)
        self.assertEqual(sut.to_list(), [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        self.assertEqual(sut.sum(), 44)
        self.assertListEqual(sut.filter(lambda i: i % 2 == 0).to_list(), [0, 2, 4, 6, 8])
        self.assertListEqual(sut.where(lambda i: i % 2 == 0).to_list(), [0, 2, 4, 6, 8])
        self.assertListEqual(sut.select(str).to_list(), ['-1', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'])
        self.assertTupleEqual(sut.where(lambda i: i % 2 == 0).to_tuple(), (0, 2, 4, 6, 8))

    def test_select_many_examples(self):
        # Example 1: Basic flattening of a list of lists
        nested_lists = [
            [1, 2, 3],
            [4, 5],
            [6, 7, 8, 9]
        ]

        result = PyLinq(nested_lists).select_many(lambda x: x).to_list()
        self.assertListEqual(result, [1, 2, 3, 4, 5, 6, 7, 8, 9])

        # Example 2: Working with objects that contain collections
        class Person:
            def __init__(self, name: str, phone_numbers: list[str]):
                self.name = name
                self.phone_numbers = phone_numbers

        people = [
            Person("Alice", ["555-1234", "555-5678"]),
            Person("Bob", ["555-8765"]),
            Person("Charlie", ["555-4321", "555-8901", "555-2345"])
        ]

        # Extract all phone numbers from all people
        all_phone_numbers = PyLinq(people).select_many(lambda p: p.phone_numbers).to_list()
        self.assertListEqual(all_phone_numbers, ['555-1234', '555-5678', '555-8765', '555-4321', '555-8901', '555-2345'])

        # With additional transformation
        formatted_numbers = (PyLinq(people)
                                .select_many(lambda p: [f"{p.name}: {num}" for num in p.phone_numbers])
                                .to_list())
        self.assertListEqual(formatted_numbers, ['Alice: 555-1234', 'Alice: 555-5678', 'Bob: 555-8765', 'Charlie: 555-4321', 'Charlie: 555-8901', 'Charlie: 555-2345'])

        # Example 3: Real-world scenario - Processing nested data structures
        departments = [
            {
                "name": "Engineering",
                "employees": [
                    {"name": "Alice", "skills": ["Python", "SQL", "AWS"]},
                    {"name": "Bob", "skills": ["Java", "C++", "Docker"]}
                ]
            },
            {
                "name": "Marketing",
                "employees": [
                    {"name": "Charlie", "skills": ["SEO", "Content Writing"]},
                    {"name": "David", "skills": ["Social Media", "Analytics", "Design"]}
                ]
            }
        ]
        expected = [
            {'name': 'Alice', 'skills': ['Python', 'SQL', 'AWS']},
            {'name': 'Bob', 'skills': ['Java', 'C++', 'Docker']},
            {'name': 'Charlie', 'skills': ['SEO', 'Content Writing']},
            {'name': 'David', 'skills': ['Social Media', 'Analytics', 'Design']}
        ]
        all_employees = PyLinq(departments).select_many(lambda d: d["employees"]).to_list()
        self.assertListEqual(all_employees, expected)
        # Get all unique skills across all employees in all departments
        all_skills = (
            PyLinq(departments)
                .select_many(lambda d: d["employees"])                 # Flatten departments to employees
                .select_many(lambda e: e["skills"])                    # Flatten employees to skills
                .distinct()                                            # Get unique skills
                .order_by()                                            # Sort alphabetically
                .to_list()
        )
        self.assertListEqual(all_skills, ['AWS', 'Analytics', 'C++', 'Content Writing', 'Design', 'Docker', 'Java', 'Python', 'SEO', 'SQL', 'Social Media'])

    def test_list_builtins_clear_index_copy_insert(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        nums.clear()
        self.assertEqual(nums.to_list(), [])

        nums = PyLinq([1, 2, 3, 4, 5])
        self.assertEqual(nums.index(3), 2)
        self.assertEqual(nums.index(6), -1)

        new_nums = nums.insert(2, 10)
        self.assertEqual(nums.to_list(), [1, 2, 10, 3, 4, 5])
        self.assertEqual(new_nums.to_list(), [1, 2, 10, 3, 4, 5])

        nums = PyLinq([1, 2, 3, 4, 5])
        new_pylinq = nums.copy()
        self.assertEqual(new_pylinq.to_list(), [1, 2, 3, 4, 5])

        nums = PyLinq([1, 2, 3, 4, 5])
        self.assertEqual(nums.pop(), 5)
        self.assertEqual(nums.to_list(), [1, 2, 3, 4])

        nums = PyLinq([1, 2, 3, 4, 5])
        self.assertEqual(nums.remove(3).to_list(), [1, 2, 4, 5])
        
    def test_reverse(self):
        # Test reverse
        nums = PyLinq([1, 2, 3, 4, 5])
        reversed_nums = nums.reverse()
        
        # Check that a new reversed collection is returned
        self.assertEqual(reversed_nums.to_list(), [5, 4, 3, 2, 1])
        
        # Check that the original is unchanged
        self.assertEqual(nums.to_list(), [1, 2, 3, 4, 5])
        
        # Test with complex objects
        people = PyLinq([
            {"name": "Alice", "age": 25},
            {"name": "Bob", "age": 30},
            {"name": "Charlie", "age": 35}
        ])
        
        reversed_people = people.reverse()
        self.assertEqual(reversed_people.to_list()[0]["name"], "Charlie")
        self.assertEqual(reversed_people.to_list()[1]["name"], "Bob")
        self.assertEqual(reversed_people.to_list()[2]["name"], "Alice")

    def test_init_and_iteration(self):
        # Test empty initialization
        empty = PyLinq()
        self.assertEqual(len(empty), 0)
        
        # Test initialization with iterable
        nums = PyLinq([1, 2, 3, 4, 5])
        self.assertEqual(len(nums), 5)
        
        # Test iteration
        items = []
        for item in nums:
            items.append(item)
        self.assertEqual(items, [1, 2, 3, 4, 5])

    def test_operators(self):
        # Test __add__
        nums1 = PyLinq([1, 2, 3])
        nums2 = [4, 5, 6]
        combined = nums1 + nums2
        self.assertEqual(combined.to_list(), [1, 2, 3, 4, 5, 6])
        
        # Test __bool__
        self.assertTrue(bool(PyLinq([1])))
        self.assertFalse(bool(PyLinq()))
        
        # Test __contains__
        nums = PyLinq([1, 2, 3, 4, 5])
        self.assertTrue(3 in nums)
        self.assertFalse(6 in nums)
        
        # Test __delitem__
        nums = PyLinq([1, 2, 3, 4, 5])
        del nums[2]
        self.assertEqual(nums.to_list(), [1, 2, 4, 5])
        del nums[1:3]
        self.assertEqual(nums.to_list(), [1, 5])
        
        # Test __eq__
        self.assertTrue(PyLinq([1, 2, 3]) == PyLinq([1, 2, 3]))
        self.assertTrue(PyLinq([1, 2, 3]) == [1, 2, 3])
        self.assertFalse(PyLinq([1, 2, 3]) == PyLinq([1, 2, 4]))
        self.assertFalse(PyLinq([1, 2, 3]) == "not comparable")
        self.assertTrue(PyLinq([1, 2, 3]) != None)  # noqa: E711
        
        # Test __getitem__
        nums = PyLinq([1, 2, 3, 4, 5])
        self.assertEqual(nums[2], 3)
        self.assertEqual(nums[1:4].to_list(), [2, 3, 4])
        with self.assertRaises(TypeError):
            nums["invalid"]
        
        # Test __iadd__
        nums = PyLinq([1, 2, 3])
        nums += [4, 5, 6]
        self.assertEqual(nums.to_list(), [1, 2, 3, 4, 5, 6])
        nums += nums  # adding a collection to itself must terminate
        self.assertEqual(nums.to_list(), [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6])
        
        # Test __len__
        self.assertEqual(len(PyLinq([1, 2, 3, 4, 5])), 5)
        
        # Test __repr__ and __str__
        nums = PyLinq([1, 2, 3])
        self.assertEqual(repr(nums), "PyLinq([1, 2, 3])")
        self.assertEqual(str(nums), "[1, 2, 3]")
        
        # Test __setitem__
        nums = PyLinq([1, 2, 3, 4, 5])
        nums[2] = 10
        self.assertEqual(nums.to_list(), [1, 2, 10, 4, 5])
        nums[1:4] = [20, 30, 40]
        self.assertEqual(nums.to_list(), [1, 20, 30, 40, 5])
        with self.assertRaises(TypeError):
            nums[1:3] = 100  # Not iterable

    def test_add_and_append(self):
        # Test add
        nums = PyLinq([1, 2, 3])
        result = nums.add(4)
        self.assertEqual(nums.to_list(), [1, 2, 3, 4])  # Original modified
        self.assertEqual(result.to_list(), [1, 2, 3, 4])  # Returns modified instance
        
        # Test append (alias for add)
        nums = PyLinq([1, 2, 3])
        result = nums.append(4)
        self.assertEqual(nums.to_list(), [1, 2, 3, 4])
        self.assertEqual(result.to_list(), [1, 2, 3, 4])

    def test_aggregate_and_reduce(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test aggregate
        sum_result = nums.aggregate(0, lambda acc, x: acc + x)
        self.assertEqual(sum_result, 15)
        
        product_result = nums.aggregate(1, lambda acc, x: acc * x)
        self.assertEqual(product_result, 120)
        
        # Test reduce (alias for aggregate)
        list_of_lists = PyLinq([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        actual_reduce = list_of_lists.reduce([], lambda acc, x: acc + x)
        self.assertEqual(actual_reduce, [1, 2, 3, 4, 5, 6, 7, 8, 9])

    def test_all_and_any(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test all
        self.assertTrue(nums.all(lambda x: x > 0))
        self.assertFalse(nums.all(lambda x: x > 3))
        
        # Test any
        self.assertTrue(nums.any(lambda x: x > 3))
        self.assertFalse(nums.any(lambda x: x > 10))
        
        # Test any with no predicate
        self.assertTrue(nums.any())
        self.assertFalse(PyLinq().any())

    def test_average(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test average with no selector
        self.assertEqual(nums.average(), 3.0)
        
        # Test average with selector
        people = PyLinq([
            {"name": "Alice", "age": 25},
            {"name": "Bob", "age": 30},
            {"name": "Charlie", "age": 35}
        ])
        self.assertEqual(people.average(lambda p: p["age"]), 30.0)
        
        # Test empty sequence
        with self.assertRaises(ValueError):
            PyLinq().average()

    def test_concat_and_extend(self):
        nums1 = PyLinq([1, 2, 3])
        nums2 = [4, 5, 6]
        
        # Test concat
        result = nums1.concat(nums2)
        self.assertEqual(result.to_list(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(nums1.to_list(), [1, 2, 3])  # Original unchanged
        
    def test_extend_mutates_and_returns_new_collection(self):
        nums = PyLinq([1, 2, 3])
        result = nums.extend([4, 5])
        self.assertEqual(nums.to_list(), [1, 2, 3, 4, 5], "extend changes the original, like list.extend")
        self.assertEqual(result.to_list(), [1, 2, 3, 4, 5])
        self.assertIsNot(result, nums, "extend returns a new PyLinq for chaining")

        # Chained mutations act on the returned collection, not the original
        result.append(6)
        self.assertEqual(nums.to_list(), [1, 2, 3, 4, 5])
        self.assertEqual(result.to_list(), [1, 2, 3, 4, 5, 6])

        # Chaining continues
        self.assertEqual(PyLinq([1]).extend([2, 3]).map(lambda x: x * 10).to_list(), [10, 20, 30])

        # Generators are consumed exactly once
        gen_source = PyLinq([1])
        self.assertEqual(gen_source.extend(x for x in [2, 3]).to_list(), [1, 2, 3])
        self.assertEqual(gen_source.to_list(), [1, 2, 3])

        # Extending with itself, like list.extend
        doubled = PyLinq([1, 2])
        self.assertEqual(doubled.extend(doubled).to_list(), [1, 2, 1, 2])

    def test_contains_and_count(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test contains
        self.assertTrue(nums.contains(3))
        self.assertFalse(nums.contains(10))
        
        # Test count
        self.assertEqual(nums.count(), 5)
        self.assertEqual(PyLinq().count(), 0)

    def test_count_value(self):
        # Test count_value with numbers
        nums = PyLinq([1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5])
        self.assertEqual(nums.count_value(1), 1)
        self.assertEqual(nums.count_value(2), 2)
        self.assertEqual(nums.count_value(3), 3)
        self.assertEqual(nums.count_value(4), 4)
        self.assertEqual(nums.count_value(5), 5)
        self.assertEqual(nums.count_value(6), 0)  # Not in list
        
        # Test count_value with strings
        words = PyLinq(["apple", "banana", "apple", "cherry", "apple", "banana"])
        self.assertEqual(words.count_value("apple"), 3)
        self.assertEqual(words.count_value("banana"), 2)
        self.assertEqual(words.count_value("cherry"), 1)
        self.assertEqual(words.count_value("date"), 0)  # Not in list
        
        # Test with empty list
        empty = PyLinq([])
        self.assertEqual(empty.count_value(42), 0)

    def test_distinct(self):
        # Test distinct with no key selector
        nums = PyLinq([1, 2, 2, 3, 3, 3, 4, 5, 5])
        self.assertEqual(nums.distinct().to_list(), [1, 2, 3, 4, 5])
        
        # Test distinct with key selector
        people = PyLinq([
            {"name": "Alice", "dept": "IT"},
            {"name": "Bob", "dept": "HR"},
            {"name": "Charlie", "dept": "IT"},
            {"name": "David", "dept": "Finance"}
        ])
        
        # Get distinct departments
        distinct_depts = people.map(lambda p: p["dept"]) \
                               .distinct() \
                               .to_list()
        self.assertListEqual(distinct_depts, ["IT", "HR", "Finance"])
        one_per_dept = people.distinct(lambda p: p["dept"]).to_list()
        self.assertEqual(len(one_per_dept), 3)
        self.assertTrue(all(d in one_per_dept for d in [
            {"name": "Alice", "dept": "IT"},
            {"name": "Bob", "dept": "HR"},
            {"name": "David", "dept": "Finance"}
        ]))

    def test_element_at(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test element_at
        self.assertEqual(nums.element_at(2), 3)
        with self.assertRaises(IndexError):
            nums.element_at(10)
        
        # Test element_at_or_default
        self.assertEqual(nums.element_at_or_default(2, 0), 3)
        self.assertEqual(nums.element_at_or_default(100, 42), 42)

    def test_except_for(self):
        nums1 = PyLinq([1, 2, 3, 4, 5])
        nums2 = [3, 4, 5, 6, 7]
        
        # Test except_for
        result = nums1.except_for(nums2)
        result2 = nums1.missing_from(nums2)
        self.assertEqual(result.to_list(), [1, 2])
        self.assertEqual(result2.to_list(), [1, 2])

    def test_filter_and_where(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test filter
        self.assertEqual(nums.filter(lambda x: x % 2 == 0).to_list(), [2, 4])
        
        # Test where (alias for filter)
        self.assertEqual(nums.where(lambda x: x % 2 == 0).to_list(), [2, 4])

    def test_first_and_first_or_default(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test first with no predicate
        self.assertEqual(nums.first(), 1)
        
        # Test first with predicate
        self.assertEqual(nums.first(lambda x: x > 3), 4)
        
        # Test first with no match
        with self.assertRaisesRegex(ValueError, "No element satisfies the condition"):
            nums.first(lambda x: x > 10)
        
        # Test first on empty sequence
        with self.assertRaisesRegex(ValueError, "Sequence contains no elements"):
            PyLinq().first()
        with self.assertRaisesRegex(ValueError, "Sequence contains no elements"):
            PyLinq().first(lambda x: True)
        
        # Test first_or_default with no predicate
        self.assertEqual(nums.first_or_default(0), 1)
        
        # Test first_or_default with predicate
        self.assertEqual(nums.first_or_default(0, lambda x: x > 3), 4)
        
        # Test first_or_default with no match
        self.assertEqual(nums.first_or_default(0, lambda x: x > 10), 0)
        
        # Test first_or_default on empty sequence
        self.assertEqual(PyLinq().first_or_default(0), 0)

    def test_for_each(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test for_each
        result = []
        nums.for_each(lambda x: result.append(x * 2))
        self.assertEqual(result, [2, 4, 6, 8, 10])

        my_func = mock.MagicMock(name="mock_func")
        nums.for_each(my_func)
        self.assertEqual(my_func.call_count, 5)

    def test_for_each_concurrent(self):
        nums = PyLinq(list(range(10)))
        
        # Test for_each_concurrent
        results = []
        lock = threading.Lock()
        
        def process(x):
            time.sleep(0.01)  # Small delay to ensure parallel execution
            with lock:
                results.append(x * 2)
        
        nums.for_each_concurrent(process, max_workers=4)
        
        # The order may be different due to for_each_concurrent execution
        self.assertEqual(sorted(results), [0, 2, 4, 6, 8, 10, 12, 14, 16, 18])

        my_func = mock.MagicMock(name="mock_func")
        nums.for_each_concurrent(my_func)
        self.assertEqual(my_func.call_count, 10)

    def test_group_by(self):
        people = PyLinq([
            {"name": "Alice", "dept": "IT"},
            {"name": "Bob", "dept": "HR"},
            {"name": "Charlie", "dept": "IT"},
            {"name": "David", "dept": "Finance"},
            {"name": "Eve", "dept": "HR"}
        ])
        
        # Test group_by
        grouped = people.group_by(lambda p: p["dept"])
        
        # Convert to dict for easier testing
        grouped_dict = {key: group.to_list() for key, group in grouped}
        
        self.assertEqual(len(grouped_dict), 3)
        self.assertEqual(len(grouped_dict["IT"]), 2)
        self.assertEqual(len(grouped_dict["HR"]), 2)
        self.assertEqual(len(grouped_dict["Finance"]), 1)

    def test_inner_join(self):
        employees = PyLinq([
            {"id": 1, "name": "Alice", "dept_id": 101},
            {"id": 2, "name": "Bob", "dept_id": 102},
            {"id": 3, "name": "Charlie", "dept_id": 101},
            {"id": 4, "name": "David", "dept_id": 103}
        ])
        
        departments = [
            {"id": 101, "name": "IT"},
            {"id": 102, "name": "HR"},
            {"id": 103, "name": "Finance"}
        ]
        
        # Test inner_join
        result = employees.inner_join(
            departments,
            lambda e: e["dept_id"],
            lambda d: d["id"],
            lambda e, d: {"name": e["name"], "dept": d["name"]}
        )
        
        expected = [
            {"name": "Alice", "dept": "IT"},
            {"name": "Bob", "dept": "HR"},
            {"name": "Charlie", "dept": "IT"},
            {"name": "David", "dept": "Finance"}
        ]
        
        self.assertEqual(result.to_list(), expected)

    def test_intersect(self):
        nums1 = PyLinq([1, 2, 3, 4, 5])
        nums2 = [3, 4, 5, 6, 7]
        
        # Test intersect
        result = nums1.intersect(nums2)
        self.assertEqual(sorted(result.to_list()), [3, 4, 5])

    def test_join_string(self):
        # Test join with strings
        words = PyLinq(["Hello", "world", "from", "PyLinq"])
        self.assertEqual(words.join(","), "Hello,world,from,PyLinq")
        
        # Test join with numbers
        nums = PyLinq([1, 2, 3, 4, 5])
        self.assertEqual(nums.join(", "), "1, 2, 3, 4, 5")

    def test_last_and_last_or_default(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test last with no predicate
        self.assertEqual(nums.last(), 5)
        
        # Test last with predicate
        self.assertEqual(nums.last(lambda x: x < 4), 3)
        
        # Test last with no match
        with self.assertRaises(ValueError):
            nums.last(lambda x: x > 10)
        
        # Test last on empty sequence
        with self.assertRaises(ValueError):
            PyLinq().last()
        
        # Test last_or_default with no predicate
        self.assertEqual(nums.last_or_default(0), 5)
        
        # Test last_or_default with predicate
        self.assertEqual(nums.last_or_default(0, lambda x: x < 4), 3)
        
        # Test last_or_default with no match
        self.assertEqual(nums.last_or_default(0, lambda x: x > 10), 0)
        
        # Test last_or_default on empty sequence
        self.assertEqual(PyLinq().last_or_default(0), 0)

    def test_map_and_select(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test map
        self.assertEqual(nums.map(lambda x: x * 2).to_list(), [2, 4, 6, 8, 10])
        
        # Test select (alias for map)
        self.assertEqual(nums.select(lambda x: x * 2).to_list(), [2, 4, 6, 8, 10])

    def test_max_and_min(self):
        nums = PyLinq([3, 1, 4, 1, 5, 9, 2, 6])
        
        # Test max with no selector
        self.assertEqual(nums.max(), 9)
        
        # Test max with selector
        people = PyLinq([
            {"name": "Alice", "age": 25},
            {"name": "Bob", "age": 30},
            {"name": "Charlie", "age": 35}
        ])
        self.assertEqual(people.max(lambda p: p["age"]), {"name": "Charlie", "age": 35})
        
        # Test min with no selector
        self.assertEqual(nums.min(), 1)
        
        # Test min with selector
        self.assertEqual(people.min(lambda p: p["age"]), {"name": "Alice", "age": 25})
        
        # Test empty sequence
        with self.assertRaises(ValueError):
            PyLinq().max()
        with self.assertRaises(ValueError):
            PyLinq().min()

    def test_order_by_and_sort(self):
        nums = PyLinq([3, 1, 4, 1, 5, 9, 2, 6])
        
        # Test order_by with no selector
        self.assertEqual(nums.order_by().to_list(), [1, 1, 2, 3, 4, 5, 6, 9])
        
        # Test order_by with selector
        people = PyLinq([
            {"name": "Charlie", "age": 35},
            {"name": "Alice", "age": 25},
            {"name": "Bob", "age": 30}
        ])
        
        sorted_by_name = people.order_by(lambda p: p["name"]).to_list()
        self.assertEqual(sorted_by_name[0]["name"], "Alice")
        self.assertEqual(sorted_by_name[1]["name"], "Bob")
        self.assertEqual(sorted_by_name[2]["name"], "Charlie")
        
        # Test sort (alias for order_by)
        self.assertEqual(nums.sort().to_list(), [1, 1, 2, 3, 4, 5, 6, 9])
        
        # Test order_by_descending
        self.assertEqual(nums.order_by_descending().to_list(), [9, 6, 5, 4, 3, 2, 1, 1])
        
        sorted_by_age_desc = people.order_by_descending(lambda p: p["age"]).to_list()
        self.assertEqual(sorted_by_age_desc[0]["name"], "Charlie")
        self.assertEqual(sorted_by_age_desc[1]["name"], "Bob")
        self.assertEqual(sorted_by_age_desc[2]["name"], "Alice")

    def test_sequence_equal(self):
        nums1 = PyLinq([1, 2, 3, 4, 5])
        nums2 = [1, 2, 3, 4, 5]
        nums3 = [1, 2, 3, 4]
        nums4 = [5, 4, 3, 2, 1]
        
        # Test sequence_equal
        self.assertTrue(nums1.sequence_equal(nums2))
        self.assertFalse(nums1.sequence_equal(nums3))
        self.assertFalse(nums1.sequence_equal(nums4))

    def test_single_and_single_or_default(self):
        # Test single with no predicate
        single_item = PyLinq([42])
        self.assertEqual(single_item.single(), 42)
        
        # Test single with predicate
        multiple_items = PyLinq([1, 2, 3, 4, 5])
        self.assertEqual(multiple_items.single(lambda x: x == 3), 3)
        
        # Test single with no match
        with self.assertRaises(ValueError):
            multiple_items.single(lambda x: x > 10)
        
        # Test single with multiple matches
        with self.assertRaises(ValueError):
            multiple_items.single(lambda x: x > 3)
        
        # Test single on empty sequence
        with self.assertRaises(ValueError):
            PyLinq().single()
        
        # Test single on sequence with multiple items and no predicate
        with self.assertRaises(ValueError):
            multiple_items.single()
        
        # Test single_or_default with no predicate
        self.assertEqual(single_item.single_or_default(0), 42)
        
        # Test single_or_default with predicate
        self.assertEqual(multiple_items.single_or_default(0, lambda x: x == 3), 3)
        
        # Test single_or_default with no match
        self.assertEqual(multiple_items.single_or_default(0, lambda x: x > 10), 0)
        
        # Test single_or_default with multiple matches
        self.assertEqual(multiple_items.single_or_default(0, lambda x: x > 3), 0)
        
        # Test single_or_default on empty sequence
        self.assertEqual(PyLinq().single_or_default(0), 0)

    def test_skip_and_skip_while(self):
        nums = PyLinq([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        # Test skip
        self.assertEqual(nums.skip(3).to_list(), [4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(nums.skip(0).to_list(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(nums.skip(20).to_list(), [])
        
        # Test skip_while
        self.assertEqual(nums.skip_while(lambda x: x < 5).to_list(), [5, 6, 7, 8, 9, 10])
        self.assertEqual(nums.skip_while(lambda x: x > 100).to_list(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(nums.skip_while(lambda x: True).to_list(), [])

    def test_sum(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        
        # Test sum with no selector
        self.assertEqual(nums.sum(), 15)
        
        # Test sum with selector
        people = PyLinq([
            {"name": "Alice", "age": 25},
            {"name": "Bob", "age": 30},
            {"name": "Charlie", "age": 35}
        ])
        self.assertEqual(people.sum(lambda p: p["age"]), 90)
        
        # Test sum on empty sequence
        self.assertEqual(PyLinq().sum(), 0)

    def test_take_and_take_while(self):
        nums = PyLinq([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        # Test take
        self.assertEqual(nums.take(3).to_list(), [1, 2, 3])
        self.assertEqual(nums.take(0).to_list(), [])
        self.assertEqual(nums.take(20).to_list(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        
        # Test take_while
        self.assertEqual(nums.take_while(lambda x: x < 5).to_list(), [1, 2, 3, 4])
        self.assertEqual(nums.take_while(lambda x: x > 100).to_list(), [])
        self.assertEqual(nums.take_while(lambda x: True).to_list(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    def test_to_collection_conversions(self):
        nums = PyLinq([3, 1, 4, 1, 5, 9, 2, 6])
        
        # Test to_list
        self.assertEqual(nums.to_list(), [3, 1, 4, 1, 5, 9, 2, 6])
        
        # Test to_tuple
        self.assertEqual(nums.to_tuple(), (3, 1, 4, 1, 5, 9, 2, 6))
        
        # Test to_set
        self.assertEqual(nums.to_set(), {1, 2, 3, 4, 5, 6, 9})
        
        # Test to_dict
        people = PyLinq([
            {"id": 1, "name": "Alice"},
            {"id": 2, "name": "Bob"},
            {"id": 3, "name": "Charlie"}
        ])
        
        # With key selector only
        result_dict = people.to_dict(lambda p: p["id"])
        expected_dict = {
            1: {'id': 1, 'name': 'Alice'}, 
            2: {'id': 2, 'name': 'Bob'}, 
            3: {'id': 3, 'name': 'Charlie'}
        }
        self.assertDictEqual(result_dict, expected_dict)

        
        # With key and value selectors
        name_dict = people.to_dict(lambda p: p["id"], lambda p: p["name"])
        self.assertEqual(name_dict, {1: "Alice", 2: "Bob", 3: "Charlie"})

    def test_union(self):
        nums1 = PyLinq([1, 2, 3, 3, 4, 5])
        nums2 = [3, 4, 5, 6, 7]
        
        # Test union
        result = nums1.union(nums2)
        self.assertEqual(result.to_set(), {1, 2, 3, 4, 5, 6, 7})

    def test_zip(self):
        nums = PyLinq([1, 2, 3, 4, 5])
        letters = ["a", "b", "c", "d", "e"]
        
        # Test zip
        result = nums.zip(letters)
        expected = [(1, "a"), (2, "b"), (3, "c"), (4, "d"), (5, "e")]
        self.assertEqual(result.to_list(), expected)
        
        # Test zip with sequences of different lengths
        short_seq = [10, 20, 30]
        result = nums.zip(short_seq)
        expected = [(1, 10), (2, 20), (3, 30)]
        self.assertEqual(result.to_list(), expected)

    def test_add_and_append_return_same_instance(self):
        nums = PyLinq([1, 2])
        self.assertIs(nums.append(3), nums)
        self.assertIs(nums.add(4), nums)
        self.assertEqual(nums.to_list(), [1, 2, 3, 4])

    def test_eq_with_unrelated_types(self):
        self.assertNotEqual(PyLinq([1]), None)
        self.assertNotEqual(PyLinq([1]), (1,))
        self.assertIn(PyLinq([1]), ["x", PyLinq([1])])

    def test_filter_then_map(self):
        nums = PyLinq([1, 2, 3, 4, 5, 6])
        self.assertEqual(nums.filter_then_map(lambda x: x % 2 == 0, str).to_list(), ["2", "4", "6"])
        self.assertEqual(PyLinq().filter_then_map(lambda x: True, str).to_list(), [])

    def test_filter_concurrent(self):
        nums = PyLinq(list(range(10)))
        self.assertEqual(nums.filter_concurrent(lambda x: x % 3 == 0, max_workers=2).to_list(), [0, 3, 6, 9])
        self.assertEqual(nums.filter_concurrent(lambda x: x > 7).to_list(), [8, 9])

    def test_map_concurrent(self):
        nums = PyLinq([1, 2, 3, 4])
        self.assertEqual(nums.map_concurrent(lambda x: x * x, max_workers=2).to_list(), [1, 4, 9, 16])
        self.assertEqual(nums.map_concurrent(str).to_list(), ["1", "2", "3", "4"])

    def test_for_each_expanded(self):
        data = PyLinq([
            {"category": "A", "items": [1, 2]},
            {"category": "B", "items": []},
            {"category": "C"},  # expander returns None
            {"category": "D", "items": [3]},
        ])
        pairs = []
        data.for_each_expanded(lambda r: r.get("items"), lambda r, i: pairs.append((r["category"], i)))
        self.assertEqual(pairs, [("A", 1), ("A", 2), ("D", 3)])

    def test_select_many_with_result_selector(self):
        departments = PyLinq([
            {"name": "Eng", "employees": ["Alice", "Bob"]},
            {"name": "HR", "employees": []},
            {"name": "Ops", "employees": None},
            {"name": "Sales", "employees": ["Charlie"]},
        ])
        result = departments.select_many(lambda d: d["employees"], lambda d, e: f"{d['name']}: {e}").to_list()
        self.assertEqual(result, ["Eng: Alice", "Eng: Bob", "Sales: Charlie"])

    def test_inner_join_drops_unmatched(self):
        employees = PyLinq([
            {"name": "Alice", "dept_id": 1},
            {"name": "Bob", "dept_id": 99},  # no matching department
            {"name": "Charlie", "dept_id": 2},
        ])
        departments = [{"id": 1, "name": "IT"}, {"id": 2, "name": "HR"}, {"id": 2, "name": "HR-2"}]
        result = employees.inner_join(
            departments,
            lambda e: e["dept_id"],
            lambda d: d["id"],
            lambda e, d: (e["name"], d["name"]),
        ).to_list()
        self.assertEqual(result, [("Alice", "IT"), ("Charlie", "HR"), ("Charlie", "HR-2")])

    def test_to_grouped_dictionary(self):
        people = PyLinq([
            {"id": 1, "name": "Alice", "dept": "IT"},
            {"id": 2, "name": "Bob", "dept": "HR"},
            {"id": 3, "name": "Charlie", "dept": "IT"},
        ])

        by_dept = people.to_grouped_dictionary(lambda p: p["dept"], lambda p: p["id"])
        self.assertEqual(by_dept, {
            "IT": {1: {"id": 1, "name": "Alice", "dept": "IT"}, 3: {"id": 3, "name": "Charlie", "dept": "IT"}},
            "HR": {2: {"id": 2, "name": "Bob", "dept": "HR"}},
        })

        names_by_dept = people.to_grouped_dictionary(lambda p: p["dept"], lambda p: p["id"], lambda p: p["name"])
        self.assertEqual(names_by_dept, {"IT": {1: "Alice", 3: "Charlie"}, "HR": {2: "Bob"}})

        self.assertEqual(PyLinq().to_grouped_dictionary(lambda p: p, lambda p: p), {})

    def test_set_operations_are_distinct_and_ordered(self):
        nums = PyLinq([5, 1, 3, 1, 5, 2])
        self.assertEqual(nums.union([4, 3, 6, 4]).to_list(), [5, 1, 3, 2, 4, 6])
        self.assertEqual(nums.intersect([1, 5, 9]).to_list(), [5, 1])
        self.assertEqual(nums.except_for([3]).to_list(), [5, 1, 2])
        self.assertEqual(nums.missing_from([3]).to_list(), [5, 1, 2])

    def test_chunk(self):
        nums = PyLinq([1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(nums.chunk(3).map(lambda c: c.to_list()).to_list(), [[1, 2, 3], [4, 5, 6], [7]])
        self.assertEqual(nums.take(6).chunk(3).map(lambda c: c.to_list()).to_list(), [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(nums.chunk(10).map(lambda c: c.to_list()).to_list(), [[1, 2, 3, 4, 5, 6, 7]])
        self.assertEqual(PyLinq().chunk(2).to_list(), [])
        for bad_size in (0, -1):
            with self.subTest(size=bad_size), self.assertRaises(ValueError):
                nums.chunk(bad_size)

    def test_count_values(self):
        words = PyLinq(["Apple", "apple", "Banana", 3, 3])
        self.assertEqual(words.count_values(), {"Apple": 1, "apple": 1, "Banana": 1, 3: 2})
        self.assertEqual(words.count_values(case_sensitive=False), {"apple": 2, "banana": 1, 3: 2})
        self.assertEqual(PyLinq().count_values(), {})

    def test_first_and_single_or_default_default_to_none(self):
        self.assertIsNone(PyLinq().first_or_default())
        self.assertIsNone(PyLinq([1, 2]).single_or_default())

    def test_flatten(self):
        nested = PyLinq([[1, 2], (3,), [], range(4, 6)])
        self.assertEqual(nested.flatten().to_list(), [1, 2, 3, 4, 5])
        self.assertEqual(PyLinq([[[1]], [[2]]]).flatten().to_list(), [[1], [2]], "only one level is flattened")

    def test_map_concurrent_async(self):
        async def double(x: int) -> int:
            await asyncio.sleep(0)
            return x * 2

        nums = PyLinq([1, 2, 3, 4])
        self.assertEqual(asyncio.run(nums.map_concurrent_async(double)).to_list(), [2, 4, 6, 8])
        self.assertEqual(asyncio.run(nums.map_concurrent_async(double, max_concurrency=2)).to_list(), [2, 4, 6, 8])
        self.assertEqual(asyncio.run(PyLinq().map_concurrent_async(double)).to_list(), [])

    def test_map_concurrent_async_respects_max_concurrency(self):
        running = 0
        peak = 0

        async def track(x: int) -> int:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.001)
            running -= 1
            return x

        asyncio.run(PyLinq(range(10)).map_concurrent_async(track, max_concurrency=3))
        self.assertLessEqual(peak, 3)

    def test_map_concurrent_async_rejects_bad_concurrency(self):
        async def identity(x):
            return x

        with self.assertRaises(ValueError):
            asyncio.run(PyLinq([1]).map_concurrent_async(identity, max_concurrency=0))

    def test_prepend(self):
        nums = PyLinq([2, 3])
        self.assertIs(nums.prepend(1), nums)
        self.assertEqual(nums.to_list(), [1, 2, 3])

    def test_to_list_returns_a_copy(self):
        nums = PyLinq([1, 2])
        as_list = nums.to_list()
        as_list.append(3)
        self.assertEqual(nums.to_list(), [1, 2])

    def test_to_pyarrow_array(self):
        fake_pyarrow = types.ModuleType("pyarrow")
        fake_pyarrow.array = mock.MagicMock(return_value="arrow-array")  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"pyarrow": fake_pyarrow}):
            self.assertEqual(PyLinq([1, 2, 3]).to_pyarrow_array(type="int64"), "arrow-array")
        fake_pyarrow.array.assert_called_once_with([1, 2, 3], type="int64")  # type: ignore[attr-defined]

    def test_to_pyarrow_array_propagates_conversion_errors(self):
        class ArrowTypeError(TypeError):
            pass

        fake_pyarrow = types.ModuleType("pyarrow")
        fake_pyarrow.array = mock.MagicMock(side_effect=ArrowTypeError("bad type"))  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"pyarrow": fake_pyarrow}), self.assertRaises(ArrowTypeError):
            PyLinq([1, "a"]).to_pyarrow_array()

    def test_to_pyarrow_array_without_pyarrow(self):
        with mock.patch.dict(sys.modules, {"pyarrow": None}), self.assertRaisesRegex(ImportError, "pip install pyarrow"):
            PyLinq([1]).to_pyarrow_array()

    def test_to_pyarrow_array_empty(self):
        with self.assertRaises(ValueError):
            PyLinq().to_pyarrow_array()

    def test_transpose(self):
        rows = PyLinq([(1, "a"), (2, "b"), (3, "c")])
        self.assertEqual(rows.transpose().map(lambda c: c.to_list()).to_list(), [[1, 2, 3], ["a", "b", "c"]])
        ragged = PyLinq([[1, 2, 3], [4, 5]])
        self.assertEqual(ragged.transpose().map(lambda c: c.to_list()).to_list(), [[1, 4], [2, 5]])
        self.assertEqual(PyLinq().transpose().to_list(), [])

    def test_transpose_errors(self):
        with self.assertRaisesRegex(TypeError, "must be iterable"):
            PyLinq([1, 2]).transpose()

        class Exploding:
            def __iter__(self):
                raise KeyError("boom")

        with self.assertRaisesRegex(RuntimeError, "unexpected error occurred during transpose"):
            PyLinq([Exploding()]).transpose()

    def test_first_last_single_errors_are_consistent(self):
        empty = PyLinq()
        nums = PyLinq([1, 2, 3])
        cases = {
            "first empty": (empty.first, "Sequence contains no elements"),
            "last empty": (empty.last, "Sequence contains no elements"),
            "single empty": (empty.single, "Sequence contains no elements"),
            "single empty with predicate": (lambda: empty.single(lambda x: True), "Sequence contains no elements"),
            "first no match": (lambda: nums.first(lambda x: x > 5), "No element satisfies the condition"),
            "last no match": (lambda: nums.last(lambda x: x > 5), "No element satisfies the condition"),
            "single no match": (lambda: nums.single(lambda x: x > 5), "No element satisfies the condition"),
            "single many": (nums.single, "Sequence contains more than one element"),
            "single many matches": (lambda: nums.single(lambda x: x > 1), "More than one element satisfies the condition"),
        }
        for name, (call, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                call()

    def test_single_stops_after_second_match(self):
        checked = []

        def is_big(x):
            checked.append(x)
            return x > 1

        with self.assertRaises(ValueError):
            PyLinq([1, 2, 3, 4, 5]).single(is_big)
        self.assertEqual(checked, [1, 2, 3])

    def test_single_or_default_does_not_swallow_predicate_errors(self):
        def broken(x):
            raise ValueError("bug in predicate")

        with self.assertRaisesRegex(ValueError, "bug in predicate"):
            PyLinq([1]).single_or_default(0, broken)

    def test_single_returns_falsy_values(self):
        self.assertIsNone(PyLinq([None]).single())
        self.assertEqual(PyLinq([0, 1]).single(lambda x: x == 0), 0)
        self.assertEqual(PyLinq([0, 1]).single_or_default(99, lambda x: x == 0), 0)
