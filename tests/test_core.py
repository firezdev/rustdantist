from __future__ import annotations

import gc
import json
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any, ClassVar

import pytest

import rustdantist
from schema import (
    Alias,
    ExtraFieldError,
    InvalidValueError,
    STRICT,
    MissingFieldError,
    Model,
    StrictError,
    UnparseableError,
    custom,
    resolve,
)


class Color(Enum):
    RED = "red"


class Address(Model):
    city: str
    zip: int


class User(Model):
    name: str
    age: int
    score: float
    active: bool
    tags: list[str]
    meta: dict[str, float]
    address: Address
    nick: int | None
    either: int | str
    color: Color
    count: ClassVar[int] = 0
    role: str = "user"

    def __init__(self, name: str) -> None:
        self.name = name


class Node(Model):
    value: int
    children: list[Node]


class Slotted(Model):
    __slots__ = ("x",)
    x: int


class WithProp(Model):
    _x: int = 0

    @property
    def x(self) -> int:
        return self._x

    @x.setter
    def x(self, v: int) -> None:
        self._x = v * 10

    x: int  # type: ignore[no-redef]


class Base(Model):
    id: int


class Child(Base):
    extra: str


class Dated(Model):
    d: date
    anything: Any
    items: list


class IntKeys(Model):
    m: dict[int, int]


custom[(str, date)] = date.fromisoformat
custom[(Decimal, int)] = int

DATA = {
    "name": "Bob", "age": "42", "score": "4.5", "active": "yes", "tags": ["a"],
    "meta": {"k": "1.5"}, "address": {"city": "Paris", "zip": "75001"},
    "nick": None, "either": "5", "color": "red",
}


def addr(zip_value: Any) -> Address:
    return Address.from_dict({"city": "a", "zip": zip_value})


def test_module_constants() -> None:
    assert rustdantist.SCHEMA_VERSION == 4
    assert rustdantist.K_MODELREF == 11


def test_setup_only_once() -> None:
    with pytest.raises(TypeError):
        rustdantist.setup(UnparseableError, InvalidValueError, MissingFieldError, None, None, resolve)


def test_full_model() -> None:
    u = User.from_dict(DATA)
    assert (u.age, u.score, u.active) == (42, 4.5, True)
    assert u.meta == {"k": 1.5}
    assert type(u.address) is Address and u.address.zip == 75001
    assert u.nick is None
    assert u.either == "5"
    assert u.color is Color.RED
    assert u.role == "user"
    assert "count" not in vars(u)


def test_own_init_untouched() -> None:
    assert User("x").name == "x"


def test_union_converts_when_no_exact_match() -> None:
    assert User.from_dict({**DATA, "nick": "7"}).nick == 7


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, 1),
        (2.0, 2),
        (" -12 ", -12),
        ("123456789012345678901234567890", 123456789012345678901234567890),
    ],
)
def test_int_coercion(value: Any, expected: int) -> None:
    assert addr(value).zip == expected


@pytest.mark.parametrize("value", [1.5, "1_000", "١٢", float("inf"), float("nan"), ""])
def test_int_invalid_value(value: Any) -> None:
    # A rule for the source type exists, but the value is wrong
    with pytest.raises(InvalidValueError, match="zip: Invalid int value"):
        addr(value)


@pytest.mark.parametrize("value", [[1], {"a": 1}, None])
def test_int_no_converter(value: Any) -> None:
    with pytest.raises(UnparseableError, match="zip: Unable to parse"):
        addr(value)


def test_str_coercion() -> None:
    assert Address.from_dict({"city": 5, "zip": 1}).city == "5"
    assert Address.from_dict({"city": True, "zip": 1}).city == "true"


@pytest.mark.parametrize(
    ("data", "error", "message"),
    [
        ({**DATA, "address": {"city": "a", "zip": "x"}}, InvalidValueError, "address.zip: Invalid int value: 'x'"),
        ({**DATA, "tags": ["a", [1]]}, UnparseableError, "tags[1]: Unable to parse [1] as str"),
        ({**DATA, "nick": "x"}, UnparseableError, "nick: Unable to parse 'x' as int | None"),
        ({**DATA, "active": "maybe"}, InvalidValueError, "active: Invalid bool value: 'maybe'"),
        ({**DATA, "tags": "not json"}, InvalidValueError, "tags: Invalid list[str] value: 'not json'"),
    ],
)
def test_error_kinds_and_paths(data: dict, error: type, message: str) -> None:
    with pytest.raises(error) as exc:
        User.from_dict(data)
    assert type(exc.value) is error
    assert str(exc.value) == message


def test_python_converter_errors_pass_through() -> None:
    # Enum conversion runs in Python; its own ValueError is not replaced
    with pytest.raises(ValueError, match="'blue' is not a valid Color") as exc:
        User.from_dict({**DATA, "color": "blue"})
    assert exc.type is ValueError


def test_missing_field() -> None:
    with pytest.raises(MissingFieldError, match="Missing required field 'zip'") as exc:
        Address.from_dict({"city": "a"})
    assert not isinstance(exc.value, ValueError)


def test_missing_nested_field_path() -> None:
    with pytest.raises(MissingFieldError) as exc:
        User.from_dict({**DATA, "address": {"city": "a"}})
    assert str(exc.value) == "address: Missing required field 'zip'"


def test_recursive_model() -> None:
    tree = Node.from_dict({"value": "1", "children": [{"value": 2, "children": []}, {"value": "3", "children": "[]"}]})
    assert [c.value for c in tree.children] == [2, 3]


def test_slots_and_property() -> None:
    assert Slotted.from_dict({"x": "5"}).x == 5
    assert WithProp.from_dict({"x": 2}).x == 20


def test_inheritance() -> None:
    assert vars(Child.from_dict({"id": "1", "extra": "e"})) == {"id": 1, "extra": "e"}
    assert vars(Base.from_dict({"id": "2"})) == {"id": 2}


def test_python_fallback_and_any() -> None:
    d = Dated.from_dict({"d": "2026-11-28", "anything": [1], "items": [1, "x"]})
    assert (d.d, d.anything, d.items) == (date(2026, 11, 28), [1], [1, "x"])


def test_json_string_containers() -> None:
    assert User.from_dict({**DATA, "tags": '["x", "y"]'}).tags == ["x", "y"]


def test_dict_key_collapse() -> None:
    with pytest.raises(InvalidValueError, match="m: Invalid"):
        IntKeys.from_dict({"m": {"1": 1, "01": 2}})


def test_input_list_not_shared() -> None:
    assert User.from_dict(DATA).tags is not DATA["tags"]


def test_no_leaks() -> None:
    # Unix-only module, the test is skipped on Windows
    resource = pytest.importorskip("resource")

    def rss() -> int:
        gc.collect()
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    bad = {**DATA, "address": {"city": "a", "zip": "x"}}
    for _ in range(20_000):
        User.from_dict(DATA)
    before = rss()
    raw, bad_raw = json.dumps(DATA), json.dumps(bad)
    validator = resolve(User)
    for _ in range(100_000):
        User.from_dict(DATA)
        validator.validate_json(raw)
        for call, arg in ((User.from_dict, bad), (validator.validate_json, bad_raw)):
            try:
                call(arg)
            except ValueError:
                pass
    # Max RSS in KB; a leak of even a few bytes per call would show here
    assert rss() - before < 2048


# ---------- fallback, unions, JSON ----------


class Amount(Model):
    value: int
    values: list[int]


class Pair(Model):
    a: int | float
    b: float | int
    c: int | None


def test_fallback_only_for_unknown_types() -> None:
    a = Amount.from_dict({"value": Decimal("5"), "values": [Decimal("1"), 2]})
    assert (a.value, a.values) == (5, [1, 2])
    # The core has a rule for str, so a wrong string never reaches the fallback
    with pytest.raises(InvalidValueError):
        Amount.from_dict({"value": "x", "values": []})
    with pytest.raises(UnparseableError):
        Amount.from_dict({"value": 1.5j, "values": []})


def test_union_tries_next_option_without_errors() -> None:
    p = Pair.from_dict({"a": "2.5", "b": "3", "c": "7"})
    assert (p.a, p.b, p.c) == (2.5, 3.0, 7)
    assert type(p.b) is float
    with pytest.raises(UnparseableError, match="a: Unable to parse 'abc' as int | float"):
        Pair.from_dict({"a": "abc", "b": 1, "c": None})


class Mutating(Model):
    items: list[Color]


def test_list_mutated_during_validation() -> None:
    data = ["red", "red", "red"]

    def shrink(v: Any) -> Color:
        data.clear()
        return Color(v)

    node = (rustdantist.K_PYFUNC, "Color", False, None, Color, shrink)
    validator = rustdantist.build((rustdantist.K_LIST, "list[Color]", False, None, node))
    with pytest.raises(RuntimeError, match="changed size"):
        validator.validate(data)


def plain(obj: Any) -> Any:
    if isinstance(obj, list):
        return [plain(x) for x in obj]
    if isinstance(obj, dict):
        return {k: plain(x) for k, x in obj.items()}
    if hasattr(obj, "__dict__") and not isinstance(obj, (type, Enum)):
        return {k: plain(x) for k, x in vars(obj).items()}
    return obj


JSON_CASES: list[tuple[type, Any]] = [
    (User, DATA),
    (User, {**DATA, "nick": "7", "tags": '["x", "y"]', "meta": '{"k": "2"}'}),
    (Node, {"value": "1", "children": [{"value": 2, "children": []}, {"value": "3", "children": "[]"}]}),
    (Dated, {"d": "2026-11-28", "anything": [1, {"a": None}], "items": [1, "x"]}),
    (Pair, {"a": "2.5", "b": "3", "c": 7}),
    (Address, {"city": 5, "zip": 2.0}),
    (Address, {"city": True, "zip": "123456789012345678901234567890"}),
    (IntKeys, {"m": {"1": "2", "3": 4}}),
]


@pytest.mark.parametrize(("cls", "data"), JSON_CASES)
def test_json_matches_dict_input(cls: type, data: Any) -> None:
    expected = plain(resolve(cls).validate(data))
    raw = json.dumps(data)
    assert plain(resolve(cls).validate_json(raw)) == expected
    assert plain(resolve(cls).validate_json(raw.encode())) == expected


JSON_ERRORS: list[tuple[type, str]] = [
    (Address, '{"city": "a", "zip": "x"}'),
    (Address, '{"city": "a", "zip": [1]}'),
    (Address, '{"city": "a"}'),
    (User, json.dumps({**DATA, "tags": ["a", [1]]})),
    (User, json.dumps({**DATA, "address": {"city": "a"}})),
    (User, json.dumps({**DATA, "color": "blue"})),
    (IntKeys, '{"m": {"1": 1, "01": 2}}'),
    (Pair, '{"a": "abc", "b": 1, "c": null}'),
]


@pytest.mark.parametrize(("cls", "raw"), JSON_ERRORS)
def test_json_errors_match_dict_input(cls: type, raw: str) -> None:
    with pytest.raises(Exception) as from_dict:
        resolve(cls).validate(json.loads(raw))
    with pytest.raises(Exception) as from_json:
        resolve(cls).validate_json(raw)
    assert type(from_json.value) is type(from_dict.value)
    assert str(from_json.value) == str(from_dict.value)


def test_json_specifics() -> None:
    v = resolve(Address)
    # A repeated key: the last one wins, like json.loads
    assert v.validate_json('{"city": "a", "zip": 1, "zip": 2}').zip == 2
    assert resolve(IntKeys).validate_json('{"m": {"1": 1, "1": 2}}').m == {1: 2}
    with pytest.raises(ValueError, match="Invalid JSON"):
        v.validate_json('{"city": ')
    with pytest.raises(TypeError):
        v.validate_json(123)
    assert resolve(Pair).validate_json('{"a": NaN, "b": Infinity, "c": null}').b == float("inf")


# ---------- models from JSON text ----------


@pytest.mark.parametrize("text", ['{"city": "P", "zip": "1"}', b'{"city": "P", "zip": "1"}'])
def test_model_from_json_text(text: str | bytes) -> None:
    u = User.from_dict({**DATA, "address": text})
    assert type(u.address) is Address and u.address.zip == 1


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        ('{"city": "P", "zip": "x"}', InvalidValueError, "address.zip: Invalid int value: 'x'"),
        ('{"city": "P"', InvalidValueError, "address: Invalid Address value"),
        ("[1, 2]", InvalidValueError, "address: Invalid Address value"),
        (5, UnparseableError, "address: Unable to parse 5 as Address"),
    ],
)
def test_model_from_json_text_errors(value: Any, error: type, message: str) -> None:
    with pytest.raises(error) as exc:
        User.from_dict({**DATA, "address": value})
    assert type(exc.value) is error
    assert str(exc.value).startswith(message)


def test_model_as_json_string_inside_json() -> None:
    raw = json.dumps({**DATA, "address": json.dumps({"city": "P", "zip": "1"})})
    assert plain(resolve(User).validate_json(raw)) == plain(resolve(User).validate(json.loads(raw)))
    assert resolve(User).validate_json(raw).address.zip == 1


# ---------- alias, forbid_extra, strict ----------


class Person(Model, forbid_extra=True):
    user_name: Annotated[str, Alias("userName")]
    age: int


def both(cls: type, data: Any) -> list[Any]:
    """Result or error of validate() and validate_json() for the same data."""
    out = []
    for call, arg in ((resolve(cls).validate, data), (resolve(cls).validate_json, json.dumps(data))):
        try:
            out.append(plain(call(arg)))
        except Exception as e:
            out.append((type(e), str(e)))
    return out


def test_alias_reads_key_and_sets_attribute() -> None:
    for got in both(Person, {"userName": "Bob", "age": "30"}):
        assert got == {"user_name": "Bob", "age": 30}


def test_alias_missing_reports_key() -> None:
    for got in both(Person, {"age": 1}):
        assert got == (MissingFieldError, "Missing required field 'userName'")


def test_forbid_extra_lists_unknown_keys_in_order() -> None:
    for got in both(Person, {"userName": "a", "age": 1, "z": 1, "user_name": 2}):
        assert got == (ExtraFieldError, "Unexpected fields: ['z', 'user_name']")


def test_forbid_extra_is_checked_before_fields() -> None:
    for got in both(Person, {"age": "x", "z": 1}):
        assert got[0] is ExtraFieldError


def test_forbid_extra_non_str_key() -> None:
    with pytest.raises(ExtraFieldError):
        Person.from_dict({"userName": "a", "age": 1, 5: 1})


def test_extra_keys_allowed_by_default() -> None:
    assert Address.from_dict({"city": "a", "zip": 1, "other": 2}).zip == 1


class StrictAddress(Model, strict=True):
    city: str
    zip: int


class StrictUser(Model, strict=True):
    age: int
    score: float
    tags: list[int]
    nick: int | None
    color: Color
    address: StrictAddress


STRICT_OK = {"age": 1, "score": 1.5, "tags": [1, 2], "nick": None, "color": "red", "address": {"city": "a", "zip": 1}}


def test_strict_accepts_exact_types_enum_and_nested_dict() -> None:
    for got in both(StrictUser, STRICT_OK):
        assert got == {**STRICT_OK, "color": Color.RED, "address": {"city": "a", "zip": 1}}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"age": "30"}, StrictError),
        ({"age": True}, StrictError),
        ({"age": 1.0}, StrictError),
        ({"score": 1}, StrictError),
        ({"tags": [1, "2"]}, StrictError),
        ({"tags": "[1]"}, StrictError),
        ({"address": '{"city": "a", "zip": 1}'}, StrictError),
        ({"address": {"city": "a", "zip": "1"}}, StrictError),
        ({"nick": "5"}, UnparseableError),
    ],
)
def test_strict_rejects_conversions(change: dict, error: type) -> None:
    for got in both(StrictUser, {**STRICT_OK, **change}):
        assert isinstance(got, tuple) and issubclass(got[0], error), got


def test_strict_error_path() -> None:
    with pytest.raises(StrictError) as exc:
        StrictUser.from_dict({**STRICT_OK, "tags": [1, "2"]})
    assert str(exc.value) == "tags[1]: Strict mode: '2' is not int"


# ---------- strict on single nodes ----------


class PartlyStrict(Model):
    exact: Annotated[int, STRICT]
    lax: int
    items: list[Annotated[int, STRICT]]
    values: dict[str, Annotated[float, STRICT]]


PARTLY_OK = {"exact": 1, "lax": "2", "items": [1, 2], "values": {"a": 1.5}}


def test_strict_field_in_lax_model() -> None:
    for got in both(PartlyStrict, PARTLY_OK):
        assert got == {"exact": 1, "lax": 2, "items": [1, 2], "values": {"a": 1.5}}
    for got in both(PartlyStrict, {**PARTLY_OK, "exact": "1"}):
        assert got == (StrictError, "exact: Strict mode: '1' is not int")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"items": [1, "2"]}, "items[1]: Strict mode: '2' is not int"),
        ({"items": [1, True]}, "items[1]: Strict mode: True is not int"),
        ({"items": [1, 2.0]}, "items[1]: Strict mode: 2.0 is not int"),
        ({"values": {"a": 1}}, "values.a: Strict mode: 1 is not float"),
    ],
)
def test_strict_items_in_lax_container(change: dict, message: str) -> None:
    for got in both(PartlyStrict, {**PARTLY_OK, **change}):
        assert got == (StrictError, message)


def test_lax_container_of_strict_items_accepts_json_string() -> None:
    got = PartlyStrict.from_dict({**PARTLY_OK, "items": "[1, 2]"})
    assert got.items == [1, 2]


def test_strict_items_long_list() -> None:
    # Long lists take the fast path for items; strict items must not use it
    items = list(range(1000))
    assert PartlyStrict.from_dict({**PARTLY_OK, "items": items}).items == items
    with pytest.raises(StrictError, match=r"items\[999\]"):
        PartlyStrict.from_dict({**PARTLY_OK, "items": [*items[:-1], "999"]})


# ---------- whitespace around numbers and bools ----------

PY_WHITESPACE = [chr(c) for c in range(0x110000) if chr(c).isspace()]


class Scalars(Model):
    i: int
    f: float
    b: bool


@pytest.mark.parametrize("ws", PY_WHITESPACE, ids=lambda c: f"U+{ord(c):04X}")
def test_strips_same_whitespace_as_python(ws: str) -> None:
    got = Scalars.from_dict({"i": f"{ws}7{ws}", "f": f"{ws}1.5{ws}", "b": f"{ws}yes{ws}"})
    assert (got.i, got.f, got.b) == (7, 1.5, True)


@pytest.mark.parametrize("ch", ["​", "﻿", "_"])
def test_other_characters_not_stripped(ch: str) -> None:
    with pytest.raises(InvalidValueError):
        addr(f"{ch}7")
