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
    Factory,
    InvalidValueError,
    STRICT,
    STRICT_SUBCLASSES,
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
    assert rustdantist.SCHEMA_VERSION == 6
    assert rustdantist.K_STRICT == 12


def test_setup_only_once() -> None:
    with pytest.raises(TypeError):
        rustdantist.setup(
            UnparseableError, InvalidValueError, StrictError, MissingFieldError, None, None, resolve, Model
        )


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

    node = (rustdantist.K_PYFUNC, "Color", None, Color, shrink)
    validator = rustdantist.build((rustdantist.K_LIST, "list[Color]", None, node))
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


class StrictUser(Model, strict=True):
    age: int
    score: float
    tags: list[int]
    meta: dict[str, int]
    nick: int | None


STRICT_OK = {"age": 1, "score": 1.5, "tags": [1, 2], "meta": {"a": 1}, "nick": None}


def test_strict_accepts_exact_types() -> None:
    for got in both(StrictUser, STRICT_OK):
        assert got == STRICT_OK


def test_strict_returns_containers_as_is() -> None:
    data = {**STRICT_OK, "tags": [1, 2], "meta": {"a": 1}}
    got = StrictUser.from_dict(data)
    assert got.tags is data["tags"] and got.meta is data["meta"]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"age": "30"}, StrictError),
        ({"age": True}, StrictError),
        ({"age": 1.0}, StrictError),
        ({"score": 1}, StrictError),
        ({"tags": [1, "2"]}, StrictError),
        ({"tags": "[1]"}, StrictError),
        ({"meta": {"a": "1"}}, StrictError),
        ({"meta": '{"a": 1}'}, StrictError),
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


class SpecialAddress(Address):
    pass


class StrictObjects(Model, strict=True):
    color: Color
    address: Address
    when: date


def test_strict_objects_need_instances() -> None:
    address = addr(1)
    got = StrictObjects.from_dict({"color": Color.RED, "address": address, "when": date(2020, 1, 1)})
    assert got.color is Color.RED and got.address is address
    for change in ({"color": "red"}, {"address": {"city": "a", "zip": 1}}, {"when": "2020-01-01"}):
        with pytest.raises(StrictError):
            StrictObjects.from_dict({"color": Color.RED, "address": address, "when": date(2020, 1, 1), **change})


def test_strict_rejects_subclasses_by_default() -> None:
    special = SpecialAddress.from_dict({"city": "a", "zip": 1})
    with pytest.raises(StrictError):
        StrictObjects.from_dict({"color": Color.RED, "address": special, "when": date(2020, 1, 1)})


class StrictSubclasses(Model, strict=STRICT_SUBCLASSES):
    address: Address
    n: int
    items: list[int]


def test_strict_allows_subclasses() -> None:
    special = SpecialAddress.from_dict({"city": "a", "zip": 1})
    got = StrictSubclasses.from_dict({"address": special, "n": True, "items": [1, False]})
    assert got.address is special and got.n is True and got.items == [1, False]
    with pytest.raises(StrictError):
        StrictSubclasses.from_dict({"address": special, "n": 1.0, "items": []})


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


# ---------- a model schema takes only a dict ----------


@pytest.mark.parametrize("data", ['{"city": "a", "zip": 1}', b'{"city": "a", "zip": 1}', [1], None])
def test_model_root_needs_dict(data: Any) -> None:
    with pytest.raises(UnparseableError):
        Address.from_dict(data)


def test_model_root_rejects_instance() -> None:
    with pytest.raises(UnparseableError):
        Address.from_dict(addr(1))


@pytest.mark.parametrize("raw", ['"{\\"city\\": \\"a\\", \\"zip\\": 1}"', "[1]", "null"])
def test_model_root_needs_json_object(raw: str) -> None:
    with pytest.raises(UnparseableError):
        resolve(Address).validate_json(raw)


def test_model_root_accepts_dict_subclass() -> None:
    from collections import OrderedDict

    assert Address.from_dict(OrderedDict(city="a", zip="1")).zip == 1


def test_model_field_still_accepts_json_text() -> None:
    assert User.from_dict({**DATA, "address": '{"city": "a", "zip": "1"}'}).address.zip == 1


# ---------- dump ----------


def test_dump_full_model() -> None:
    u = User.from_dict(DATA)
    d = u.to_dict()
    assert d["address"] == {"city": "Paris", "zip": 75001}
    assert d["color"] is Color.RED
    assert d["role"] == "user"
    assert "count" not in d
    assert User.from_dict(d).to_dict() == d


def test_dump_uses_aliases() -> None:
    assert Person.from_dict({"userName": "Bob", "age": 1}).to_dict() == {"userName": "Bob", "age": 1}


def test_dump_copies_containers() -> None:
    u = User.from_dict(DATA)
    d = u.to_dict()
    assert d["tags"] == u.tags and d["tags"] is not u.tags
    assert d["meta"] == u.meta and d["meta"] is not u.meta


def test_dump_nested_lists() -> None:
    tree = Node.from_dict({"value": 1, "children": [{"value": 2, "children": [{"value": 3, "children": []}]}]})
    assert tree.to_dict() == {"value": 1, "children": [{"value": 2, "children": [{"value": 3, "children": []}]}]}


class Holder(Model):
    items: list[Address]
    by_name: dict[str, Address]
    anything: Any


def test_dump_models_in_containers_and_any() -> None:
    h = Holder.from_dict({
        "items": [{"city": "a", "zip": 1}],
        "by_name": {"x": {"city": "b", "zip": 2}},
        "anything": [addr(3), {"k": addr(4)}],
    })
    assert h.to_dict() == {
        "items": [{"city": "a", "zip": 1}],
        "by_name": {"x": {"city": "b", "zip": 2}},
        "anything": [{"city": "a", "zip": 3}, {"k": {"city": "a", "zip": 4}}],
    }


class Tagged(Address):
    tag: str


class CustomDump(Address):
    def to_dict(self) -> dict:
        return {"custom": self.city}


def test_dump_subclass_uses_its_own_fields() -> None:
    tagged = Tagged.from_dict({"city": "a", "zip": 1, "tag": "t"})
    u = User.from_dict({**DATA, "address": tagged})
    assert u.to_dict()["address"] == {"city": "a", "zip": 1, "tag": "t"}


def test_dump_calls_overridden_to_dict_of_nested_model() -> None:
    custom_addr = CustomDump.from_dict({"city": "a", "zip": 1})
    u = User.from_dict({**DATA, "address": custom_addr})
    assert u.to_dict()["address"] == {"custom": "a"}
    h = Holder.from_dict({"items": [custom_addr], "by_name": {}, "anything": custom_addr})
    assert h.to_dict()["items"] == [{"custom": "a"}]
    assert h.to_dict()["anything"] == {"custom": "a"}


def test_dump_list_subclass_becomes_list() -> None:
    class Items(list):
        pass

    h = Holder.from_dict({"items": [], "by_name": {}, "anything": Items([addr(1)])})
    got = h.to_dict()["anything"]
    assert type(got) is list and got == [{"city": "a", "zip": 1}]


def test_dump_missing_attribute() -> None:
    with pytest.raises(MissingFieldError, match="'age'"):
        User("x").to_dict()


def test_dump_reads_properties_and_slots() -> None:
    assert WithProp.from_dict({"x": 2}).to_dict()["x"] == 20
    assert Slotted.from_dict({"x": "1"}).to_dict() == {"x": 1}


def test_dump_other_attribute_errors_propagate() -> None:
    class Broken(Model):
        @property
        def x(self) -> int:
            raise RuntimeError("boom")

        x: int  # type: ignore[no-redef]

    with pytest.raises(RuntimeError, match="boom"):
        Broken.__new__(Broken).to_dict()


# ---------- factories for absent fields ----------


class WithFactories(Model):
    tags: list[str] = []
    meta: dict[str, list[int]] = {"a": []}
    ids: Annotated[list[int], Factory(lambda: [0])]
    role: str = "user"


def test_factory_values_for_absent_fields() -> None:
    for call, arg in ((WithFactories.from_dict, {}), (resolve(WithFactories).validate_json, "{}")):
        got = call(arg)
        assert (got.tags, got.meta, got.ids) == ([], {"a": []}, [0])
        # Immutable defaults still come from the class
        assert "role" not in vars(got)


def test_factory_gives_each_instance_its_own_copy() -> None:
    a, b = WithFactories.from_dict({}), WithFactories.from_dict({})
    a.tags.append("x")
    a.meta["a"].append(1)
    a.ids.append(1)
    assert (b.tags, b.meta, b.ids) == ([], {"a": []}, [0])
    assert WithFactories.tags == [] and WithFactories.meta == {"a": []}


def test_given_value_skips_factory() -> None:
    got = WithFactories.from_dict({"tags": ["a"], "ids": ["5"]})
    assert (got.tags, got.ids) == (["a"], [5])


def _broken_factory() -> list:
    raise ValueError("boom")


class BrokenFactory(Model):
    x: Annotated[list[int], Factory(_broken_factory)]


def test_factory_error_propagates() -> None:
    with pytest.raises(ValueError, match="boom"):
        BrokenFactory.from_dict({})


def test_factory_with_setattr_model() -> None:
    class Logged(Model):
        x: list[int] = []
        log: ClassVar[list] = []

        def __setattr__(self, name: str, value: Any) -> None:
            self.log.append(name)
            super().__setattr__(name, value)

    assert Logged.from_dict({}).x == []
    assert Logged.log == ["x"]
