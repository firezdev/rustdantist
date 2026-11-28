"""Minimal spec builder used by the tests.

It mirrors what pydantist does: read annotations once per class,
turn them into a spec and let the Rust core do the validation.
"""

import json
import sys
from enum import Enum
from types import NoneType, UnionType
from typing import Any, Callable, ClassVar, Union, get_args, get_origin, get_type_hints

import rustdantist as rs

_SIMPLE = {str: rs.K_STR, int: rs.K_INT, float: rs.K_FLOAT, bool: rs.K_BOOL, NoneType: rs.K_NONE}


class _PathError:
    """Errors in tests keep a path, to check that the core fills it in."""

    path: tuple[str | int, ...] = ()

    def _loc(self) -> str:
        loc = ""
        for p in self.path:
            loc += f"[{p}]" if isinstance(p, int) else (f".{p}" if loc else str(p))
        return loc

    def _with_loc(self, msg: str) -> str:
        loc = self._loc()
        return f"{loc}: {msg}" if loc else msg


class UnparseableError(_PathError, ValueError):
    """No converter for the value's type."""

    def __init__(self, value: Any, type_name: str):
        super().__init__(value, type_name)
        self.value = value
        self.type_name = type_name

    def __str__(self) -> str:
        return self._with_loc(f"Unable to parse {self.value!r} as {self.type_name}")


class InvalidValueError(_PathError, ValueError):
    """A converter exists, but the value is wrong."""

    def __init__(self, value: Any, type_name: str):
        super().__init__(value, type_name)
        self.value = value
        self.type_name = type_name

    def __str__(self) -> str:
        return self._with_loc(f"Invalid {self.type_name} value: {self.value!r}")


class MissingFieldError(_PathError, KeyError):
    def __init__(self, field: str):
        super().__init__(field)
        self.field = field

    def __str__(self) -> str:
        return self._with_loc(f"Missing required field {self.field!r}")


custom: dict[tuple[type, type], Callable[[Any], Any]] = {}


def _name(tp: Any) -> str:
    return tp.__name__ if isinstance(tp, type) else str(tp)


def _fallback(tp: Any) -> Callable[[Any], Any]:
    if isinstance(tp, type) and issubclass(tp, Enum):
        # A converter exists, so a wrong value raises the Enum's own ValueError
        return tp

    def conv_custom(v: Any) -> Any:
        fn = custom.get((type(v), tp))
        if fn is None:
            raise UnparseableError(v, _name(tp))
        return fn(v)

    return conv_custom


def _custom_only(tp: Any) -> Callable[[Any], Any]:
    # Fallback for built-in kinds: only user converters, the core handles the rest
    def conv(v: Any) -> Any:
        fn = custom.get((type(v), tp))
        if fn is None:
            raise UnparseableError(v, _name(tp))
        return fn(v)

    return conv


def spec_of(tp: Any) -> tuple:
    if tp is Any:
        return (rs.K_ANY, "Any")
    if tp in _SIMPLE:
        return (_SIMPLE[tp], _name(tp), _custom_only(tp))
    origin, args = get_origin(tp), get_args(tp)
    if tp is list or origin is list:
        return (rs.K_LIST, _name(tp), spec_of(args[0] if args else Any), _custom_only(list))
    if tp is dict or origin is dict:
        k, v = args if args else (Any, Any)
        return (rs.K_DICT, _name(tp), spec_of(k), spec_of(v), _custom_only(dict))
    if origin is Union or origin is UnionType:
        exact = tuple(a for a in args if a in _SIMPLE)
        return (rs.K_UNION, _name(tp), tuple(spec_of(a) for a in args), exact)
    if isinstance(tp, type) and issubclass(tp, Model):
        return (rs.K_MODELREF, tp.__name__, tp)
    return (rs.K_PYFUNC, _name(tp), tp if isinstance(tp, type) else None, _fallback(tp))


def _needs_setattr(cls: type, names: tuple[str, ...]) -> bool:
    if cls.__setattr__ is not object.__setattr__:
        return True
    if not hasattr(object.__new__(cls), "__dict__"):
        return True
    return any(hasattr(type(getattr(cls, n, None)), "__set__") for n in names)


def resolve(cls: type) -> rs.Validator:
    validator = cls.__dict__.get("_rs_validator")
    if validator is None:
        fields = [
            (name, tp)
            for name, tp in get_type_hints(cls).items()
            if tp is not ClassVar and get_origin(tp) is not ClassVar
        ]
        names = tuple(sys.intern(n) for n, _ in fields)
        validator = rs.build((
            rs.K_MODEL,
            cls.__name__,
            cls,
            names,
            tuple(spec_of(tp) for _, tp in fields),
            tuple(hasattr(cls, n) for n in names),
            _needs_setattr(cls, names),
        ))
        type.__setattr__(cls, "_rs_validator", validator)
        # Later calls go straight to Rust, without a Python frame
        type.__setattr__(cls, "from_dict", validator.validate)
    return validator


def _lazy_from_dict(cls: type, data: dict) -> Any:
    return resolve(cls).validate(data)


class Model:
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Own entry per class, so a subclass never reuses its parent's validator
        cls.from_dict = classmethod(_lazy_from_dict)


rs.setup(UnparseableError, InvalidValueError, MissingFieldError, json.loads, resolve)
