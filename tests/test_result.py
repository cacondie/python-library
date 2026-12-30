from unittest import TestCase

from pylinq.option import NoneOption, Some
from pylinq.result import Err, Ok, Result


def parse_int(text: str) -> Result[int, str]:
    try:
        return Ok(int(text))
    except ValueError:
        return Err(f"'{text}' is not an int")


class ResultConstructionTests(TestCase):
    def test_ok_and_err(self):
        self.assertTrue(Ok(1).is_ok())
        self.assertFalse(Ok(1).is_err())
        self.assertTrue(Err("bad").is_err())
        self.assertFalse(Err("bad").is_ok())
        self.assertIsInstance(Ok(1), Result)
        self.assertIsInstance(Err("bad"), Result)

    def test_ok_none_is_a_valid_success(self):
        unit = Ok(None)
        self.assertTrue(unit.is_ok())
        self.assertIsNone(unit.unwrap())
        self.assertIsNone(unit.expect("should be fine"))
        self.assertIsNone(unit.unwrap_or(5))
        self.assertEqual(unit.map(lambda _: "done").unwrap(), "done")

    def test_err_none_is_a_valid_error(self):
        result = Err(None)
        self.assertTrue(result.is_err())
        self.assertIsNone(result.unwrap_err())
        self.assertIsNone(result.expect_err("expected an error"))


class ResultMethodTests(TestCase):
    def test_map(self):
        self.assertEqual(Ok(2).map(lambda x: x * 3), Ok(6))
        self.assertEqual(Err("bad").map(lambda x: x * 3), Err("bad"))

    def test_and_then(self):
        self.assertEqual(Ok("42").and_then(parse_int), Ok(42))
        self.assertEqual(Ok("abc").and_then(parse_int), Err("'abc' is not an int"))
        self.assertEqual(Err("earlier failure").and_then(parse_int), Err("earlier failure"))

    def test_unwrap(self):
        self.assertEqual(Ok(5).unwrap(), 5)
        with self.assertRaisesRegex(TypeError, "Called unwrap on an error: bad"):
            Err("bad").unwrap()

    def test_unwrap_or(self):
        self.assertEqual(Ok(5).unwrap_or(10), 5)
        self.assertEqual(Ok(0).unwrap_or(10), 0)
        self.assertEqual(Err("bad").unwrap_or(10), 10)

    def test_unwrap_or_else(self):
        self.assertEqual(Ok(5).unwrap_or_else(len), 5)
        self.assertEqual(Err("four").unwrap_or_else(len), 4)

    def test_unwrap_err(self):
        self.assertEqual(Err("bad").unwrap_err(), "bad")
        with self.assertRaisesRegex(TypeError, "Called unwrap_err on an Ok value"):
            Ok(1).unwrap_err()

    def test_contains(self):
        self.assertTrue(Ok(5).contains(5))
        self.assertFalse(Ok(5).contains(6))
        self.assertFalse(Err(5).contains(5))

    def test_contains_err(self):
        self.assertTrue(Err("bad").contains_err("bad"))
        self.assertFalse(Err("bad").contains_err("other"))
        self.assertFalse(Ok("bad").contains_err("bad"))

    def test_contains_err_type(self):
        result = Err(FileNotFoundError("config.toml"))
        self.assertTrue(result.contains_err_type(FileNotFoundError))
        self.assertTrue(result.contains_err_type(OSError), "subclasses should match")
        self.assertFalse(result.contains_err_type(ValueError))
        self.assertFalse(Ok(1).contains_err_type(Exception))

    def test_or_else(self):
        self.assertEqual(Ok(1).or_else(lambda e: Ok(99)), Ok(1))
        self.assertEqual(Err("bad").or_else(lambda e: Ok(len(e))), Ok(3))
        self.assertEqual(Err("bad").or_else(lambda e: Err(e.upper())), Err("BAD"))

    def test_map_err(self):
        self.assertEqual(Ok(1).map_err(str.upper), Ok(1))
        self.assertEqual(Err("bad").map_err(str.upper), Err("BAD"))

    def test_expect(self):
        self.assertEqual(Ok(1).expect("should not fail"), 1)
        with self.assertRaisesRegex(TypeError, "Loading config: missing file"):
            Err("missing file").expect("Loading config")

    def test_expect_err(self):
        self.assertEqual(Err("bad").expect_err("should be an error"), "bad")
        with self.assertRaisesRegex(TypeError, "Expected failure: 1"):
            Ok(1).expect_err("Expected failure")

    def test_ok_and_err_convert_to_option(self):
        self.assertEqual(Ok(1).ok(), Some(1))
        self.assertEqual(Ok(None).ok(), Some(None))
        self.assertEqual(Err("bad").ok(), NoneOption)
        self.assertEqual(Err("bad").err(), Some("bad"))
        self.assertEqual(Ok(1).err(), NoneOption)

    def test_equality_and_hashing(self):
        self.assertEqual(Ok(1), Ok(1))
        self.assertNotEqual(Ok(1), Ok(2))
        self.assertNotEqual(Ok(1), Err(1))
        self.assertEqual(Err("bad"), Err("bad"))
        self.assertNotEqual(Err("bad"), Err("worse"))
        self.assertNotEqual(Ok(None), Err(None))
        self.assertNotEqual(Ok(1), 1)
        self.assertEqual(len({Ok(1), Ok(1), Err(1), Err(1)}), 2)

    def test_repr(self):
        self.assertEqual(repr(Ok(1)), "Ok(Result(_value: 1))")
        self.assertEqual(repr(Err("bad")), "Err(Result(_error: bad))")


class UnknownResultVariantTests(TestCase):
    """A bare Result is neither Ok nor Err; the guards should refuse to guess."""

    def test_unknown_variant_guards(self):
        bare: Result[int, str] = Result()
        self.assertFalse(bare.is_ok())
        self.assertFalse(bare.is_err())
        calls = [
            lambda: bare.map(str),
            lambda: bare.and_then(lambda x: Ok(x)),
            bare.unwrap,
            lambda: bare.unwrap_or_else(len),
            bare.unwrap_err,
            lambda: bare.or_else(lambda e: Ok(1)),
            lambda: bare.map_err(str),
            lambda: bare.expect("msg"),
            lambda: bare.expect_err("msg"),
        ]
        for call in calls:
            with self.subTest(call=call), self.assertRaises(AssertionError):
                call()
        self.assertEqual(bare.unwrap_or(7), 7)
