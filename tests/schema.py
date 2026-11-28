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


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


MISSING = _Missing()


class UnparseableError(ValueError):
    def __init__(self, value: Any, type_name: str):
        super().__init__(value, type_name)
        self.value = value
        self.type_name = type_name
        self.path: tuple[str | int, ...] = ()

    def __str__(self) -> str:
        loc = ""
        for p in self.path:
            loc += f"[{p}]" if isinstance(p, int) else (f".{p}" if loc else str(p))
        msg = "field required" if self.value is MISSING else f"Unable to parse {self.value!r} as {self.type_name}"
        return f"{loc}: {msg}" if loc else msg


custom: dict[tuple[type, type], Callable[[Any], Any]] = {}


def _name(tp: Any) -> str:
    return tp.__name__ if isinstance(tp, type) else str(tp)


def _fallback(tp: Any) -> Callable[[Any], Any]:
    if isinstance(tp, type) and issubclass(tp, Enum):
        def conv_enum(v: Any) -> Any:
            try:
                return tp(v)
            except ValueError:
                raise UnparseableError(v, tp.__name__) from None
        return conv_enum

    def conv_custom(v: Any) -> Any:
        fn = custom.get((type(v), tp))
        if fn is None:
            raise UnparseableError(v, _name(tp))
        return fn(v)

    return conv_custom


def spec_of(tp: Any) -> tuple:
    if tp is Any:
        return (rs.K_ANY, "Any")
    if tp in _SIMPLE:
        return (_SIMPLE[tp], _name(tp))
    origin, args = get_origin(tp), get_args(tp)
    if tp is list or origin is list:
        return (rs.K_LIST, _name(tp), spec_of(args[0] if args else Any))
    if tp is dict or origin is dict:
        k, v = args if args else (Any, Any)
        return (rs.K_DICT, _name(tp), spec_of(k), spec_of(v))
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


rs.setup(UnparseableError, json.loads, resolve, MISSING)
