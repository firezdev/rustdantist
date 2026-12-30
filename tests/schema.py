"""Minimal spec builder used by the tests.

It mirrors what pydantist does: read annotations once per class,
turn them into a spec and let the Rust core do the validation.
"""

import json
import sys
from copy import deepcopy
from functools import partial
from enum import Enum
from types import NoneType, UnionType
from typing import Annotated, Any, Callable, ClassVar, Union, get_args, get_origin, get_type_hints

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


class StrictError(UnparseableError):
    """strict=True and the value doesn't have the exact type."""

    def __str__(self) -> str:
        return self._with_loc(f"Strict mode: {self.value!r} is not {self.type_name}")


class ExtraFieldError(_PathError, KeyError):
    def __init__(self, keys: list):
        super().__init__(keys)
        self.keys = keys

    def __str__(self) -> str:
        return self._with_loc(f"Unexpected fields: {self.keys!r}")


class Alias:
    def __init__(self, key: str):
        self.key = key


class Factory:
    """Annotated[list[int], Factory(list)]: a value for an absent field, like pydantist's default_factory."""

    def __init__(self, fn: Callable[[], Any]):
        self.fn = fn


class StrictMark:
    """Annotated[int, STRICT] makes one node strict, like pydantist's field Config."""

    def __init__(self, subclasses: bool = False):
        self.subclasses = subclasses


STRICT = StrictMark()
STRICT_SUBCLASSES = StrictMark(subclasses=True)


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
        # A wrong value raises the Enum's own ValueError
        return tp
    return _custom_only(tp)


def _custom_only(tp: Any) -> Callable[[Any], Any]:
    # Fallback for built-in kinds: user converters only
    def conv(v: Any) -> Any:
        fn = custom.get((type(v), tp))
        if fn is None:
            raise UnparseableError(v, _name(tp))
        return fn(v)

    return conv


def spec_of(tp: Any, strict: StrictMark | None = None) -> tuple:
    """Node (kind, type_name, fallback, *args); strict follows pydantist: Union first, then a type check."""
    if get_origin(tp) is Annotated:
        tp, *meta = get_args(tp)
        return spec_of(tp, next((m for m in meta if isinstance(m, StrictMark)), strict))
    if tp is Any:
        return (rs.K_ANY, "Any", None)
    origin, args = get_origin(tp), get_args(tp)
    if origin is Union or origin is UnionType:
        exact = tuple(a for a in args if a in _SIMPLE)
        return (rs.K_UNION, _name(tp), None, tuple(spec_of(a, strict) for a in args), exact)
    if strict is not None and isinstance(cls := origin or tp, type):
        items: tuple = ()
        variadic = True
        if cls is tuple and origin is tuple and args[-1:] != (...,):
            # tuple[X, Y] and tuple[()]: a node per position
            items, variadic = tuple(spec_of(a, strict) for a in args), False
        elif args and cls in (list, set, frozenset, tuple):
            items = (spec_of(args[0], strict),)
        elif args and cls is dict:
            items = (spec_of(args[0], strict), spec_of(args[1], strict))
        return (rs.K_STRICT, _name(tp), None, cls, strict.subclasses, items, variadic)
    if tp in _SIMPLE:
        return (_SIMPLE[tp], _name(tp), _custom_only(tp))
    if tp is list or origin is list:
        return (rs.K_LIST, _name(tp), _custom_only(tp), spec_of(args[0] if args else Any))
    if tp is dict or origin is dict:
        k, v = args if args else (Any, Any)
        return (rs.K_DICT, _name(tp), _custom_only(tp), spec_of(k), spec_of(v))
    if tp is tuple or origin is tuple:
        if tp is tuple or args[-1:] == (...,):
            return (rs.K_TUPLE, _name(tp), _custom_only(tp), (spec_of(args[0] if args else Any),), True)
        return (rs.K_TUPLE, _name(tp), _custom_only(tp), tuple(spec_of(a) for a in args), False)
    if (cls := origin or tp) in (set, frozenset):
        return (rs.K_SET, _name(tp), _custom_only(tp), spec_of(args[0] if args else Any), cls is frozenset)
    if isinstance(tp, type) and issubclass(tp, Model):
        return (rs.K_MODELREF, tp.__name__, _custom_only(tp), tp)
    return (rs.K_PYFUNC, _name(tp), None, tp if isinstance(tp, type) else None, _fallback(tp))


def _needs_setattr(cls: type, names: tuple[str, ...]) -> bool:
    if cls.__setattr__ is not object.__setattr__:
        return True
    if not hasattr(object.__new__(cls), "__dict__"):
        return True
    return any(hasattr(type(getattr(cls, n, None)), "__set__") for n in names)


def resolve(cls: type) -> rs.Validator:
    validator = cls.__dict__.get("_rs_validator")
    if validator is None:
        specs = []
        for name, tp in get_type_hints(cls, include_extras=True).items():
            if tp is ClassVar or get_origin(tp) is ClassVar:
                continue
            key, factory = name, None
            if get_origin(tp) is Annotated:
                meta = get_args(tp)[1:]
                key = next((m.key for m in meta if isinstance(m, Alias)), name)
                factory = next((m.fn for m in meta if isinstance(m, Factory)), None)
            has_default = hasattr(cls, name)
            if factory is None and has_default and type(default := getattr(cls, name)).__hash__ is None:
                # A mutable class default is copied for each instance, like pydantist does
                factory, has_default = partial(deepcopy, default), False
            node = spec_of(tp, cls._strict)
            # (name, key, node, has_default, factory, info for the missing() factory)
            specs.append((sys.intern(name), key, node, has_default, factory, key))
        names = tuple(f[0] for f in specs)
        validator = rs.build((
            rs.K_MODEL,
            cls.__name__,
            None,
            cls,
            tuple(specs),
            cls._forbid_extra,
            _needs_setattr(cls, names),
            cls.to_dict is not Model.to_dict,
        ))
        type.__setattr__(cls, "_rs_validator", validator)
        # Later calls go straight to Rust, without a Python frame
        type.__setattr__(cls, "from_dict", validator.validate)
    return validator


def _lazy_from_dict(cls: type, data: dict) -> Any:
    return resolve(cls).validate(data)


class Model:
    _strict: ClassVar[StrictMark | None] = None
    _forbid_extra: ClassVar[bool] = False

    def __init_subclass__(
        cls, strict: bool | StrictMark = False, forbid_extra: bool = False, **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls._strict = STRICT if strict is True else (strict or None)
        cls._forbid_extra = forbid_extra
        # Own entry per class, so a subclass never reuses its parent's validator
        cls.from_dict = classmethod(_lazy_from_dict)

    def to_dict(self) -> dict:
        return resolve(type(self)).dump(self)


rs.setup(
    UnparseableError,
    InvalidValueError,
    StrictError,
    MissingFieldError,
    ExtraFieldError,
    json.loads,
    resolve,
    Model,
)
