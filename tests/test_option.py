from unittest import TestCase

from pylinq.option import NoneOption, None_, Option, Some
from pylinq.result import Err, Ok


def safe_divide(numerator: float, denominator: float) -> Option[float]:
    return NoneOption if denominator == 0 else Some(numerator / denominator)


class OptionTests(TestCase):
    def test_is_some_and_is_none(self):
        self.assertTrue(Some(1).is_some())
        self.assertFalse(Some(1).is_none())
        self.assertTrue(NoneOption.is_none())
        self.assertFalse(NoneOption.is_some())

    def test_some_can_hold_falsy_values(self):
        self.assertTrue(Some(None).is_some())
        self.assertEqual(Some(0).unwrap(), 0)
        self.assertEqual(Some("").unwrap_or("default"), "")

    def test_unwrap(self):
        self.assertEqual(Some(5).unwrap(), 5)
        with self.assertRaises(ValueError):
            NoneOption.unwrap()

    def test_unwrap_or(self):
        self.assertEqual(Some(5).unwrap_or(10), 5)
        self.assertEqual(NoneOption.unwrap_or(10), 10)

    def test_unwrap_or_else(self):
        calls = []

        def make_default() -> int:
            calls.append(1)
            return 10

        self.assertEqual(Some(5).unwrap_or_else(make_default), 5)
        self.assertEqual(calls, [], "default factory should not run for Some")
        self.assertEqual(NoneOption.unwrap_or_else(make_default), 10)
        self.assertEqual(calls, [1])

    def test_map(self):
        self.assertEqual(Some(2).map(lambda x: x * 10), Some(20))
        self.assertTrue(NoneOption.map(lambda x: x * 10).is_none())

    def test_and_then(self):
        self.assertEqual(Some(10).and_then(lambda x: safe_divide(x, 2)), Some(5.0))
        self.assertTrue(Some(10).and_then(lambda x: safe_divide(x, 0)).is_none())
        self.assertTrue(NoneOption.and_then(lambda x: safe_divide(x, 2)).is_none())

    def test_chaining(self):
        result = Some(100).and_then(lambda x: safe_divide(x, 4)).map(int).unwrap_or(-1)
        self.assertEqual(result, 25)
        result = Some(100).and_then(lambda x: safe_divide(x, 0)).map(int).unwrap_or(-1)
        self.assertEqual(result, -1)

    def test_some_equality(self):
        self.assertEqual(Some(1), Some(1))
        self.assertNotEqual(Some(1), Some(2))
        self.assertNotEqual(Some(1), 1)
        self.assertNotEqual(Some(None), NoneOption)

    def test_none_equality(self):
        self.assertEqual(NoneOption, None_())
        self.assertTrue(NoneOption == None)  # noqa: E711
        self.assertNotEqual(NoneOption, Some(1))
        self.assertNotEqual(NoneOption, 0)

    def test_hashing(self):
        self.assertEqual(hash(Some(1)), hash(Some(1)))
        self.assertEqual({Some(1), Some(1), Some(2)}, {Some(1), Some(2)})
        self.assertEqual(hash(NoneOption), hash(None_()))
        self.assertEqual(len({NoneOption, None_()}), 1)

    def test_repr_and_str(self):
        self.assertEqual(repr(Some(5)), "Some(5)")
        self.assertEqual(repr(Some("a")), "Some('a')")
        self.assertEqual(repr(NoneOption), "NoneOption")
        self.assertEqual(str(NoneOption), "NoneOption")

    def test_ok_or(self):
        self.assertEqual(Some(1).ok_or("missing"), Ok(1))
        self.assertEqual(NoneOption.ok_or("missing"), Err("missing"))
