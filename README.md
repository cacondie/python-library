# python-library
Here are some sample usages:
```python
split_by_semi_colon = raw_cookie_string.split(";")
for cookie_section in split_by_semi_colon:
    split_cookie = cookie_section.split("=")
    if len(split_cookie) > 2:
        return Err(NotImplementedError("Not ready for this"))
    cookie_name = split_cookie[0].strip()
    cookie_value = split_cookie[1].strip()
    cookies[cookie_name] = cookie_value
```
Refactored to:
```python
def split_cookie(cookie_section: str) -> Result[tuple[str, str], Exception]:
    cookie_parts = cookie_section.split("=")
    if len(cookie_parts) > 2:
        return Err(NotImplementedError("Not ready for this"))
    return Ok((cookie_parts[0].strip(), cookie_parts[1].strip()))

cookies = PyLinq(raw_cookie_string.split(";")) \
    .map(lambda c: split_cookie(c).unwrap()) \
    .to_dict(lambda c: c[0], lambda c: c[1])
```

## Building a wheel

Build with [uv](https://docs.astral.sh/uv/) from the project root:

```bash
uv build            # wheel + source distribution
uv build --wheel    # wheel only
```

The output goes to `dist/`, e.g. `dist/pylinq-0.2.0-py3-none-any.whl`. This is a pure-Python
wheel, so the same file works on any OS. It includes `py.typed`, so type checkers pick up the
library's type hints.

The wheel is built from the files on disk, not from git, so commit first if you want it to
match a known commit. Bump the version before building a new release, so each wheel has a
distinct filename and pip treats it as an upgrade. Either edit `version` in `pyproject.toml`,
or with uv 0.7 or newer (`uv self update` to upgrade):

```bash
uv version --bump patch   # e.g. 0.2.0 -> 0.2.1
```

## Installing the wheel

Requires Python 3.13 or newer. Install with any of:

```bash
pip install pylinq-0.2.0-py3-none-any.whl
uv pip install pylinq-0.2.0-py3-none-any.whl
uv add ./pylinq-0.2.0-py3-none-any.whl     # add it as a dependency of a uv project
```

Then import from the package's modules:

```python
from pylinq.pylinq import PyLinq
from pylinq.option import Some, NoneOption
from pylinq.result import Ok, Err
```

## Development

```bash
uv sync          # install the project and dev tools
uv run pytest    # run the tests (coverage must stay at 100%)
uv run mypy src  # type check
```

