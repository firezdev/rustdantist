from __future__ import annotations

import gc
from datetime import date
from enum import Enum
from typing import Any, ClassVar

import pytest

import rustdantist
from schema import Model, UnparseableError, custom, resolve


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

DATA = {
    "name": "Bob", "age": "42", "score": "4.5", "active": "yes", "tags": ["a"],
    "meta": {"k": "1.5"}, "address": {"city": "Paris", "zip": "75001"},
    "nick": None, "either": "5", "color": "red",
}


def addr(zip_value: Any) -> Address:
    return Address.from_dict({"city": "a", "zip": zip_value})


def test_module_constants() -> None:
    assert rustdantist.SCHEMA_VERSION == 1
    assert rustdantist.K_MODELREF == 11


def test_setup_only_once() -> None:
    with pytest.raises(TypeError):
        rustdantist.setup(UnparseableError, None, resolve, None)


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


@pytest.mark.parametrize("value", [1.5, "1_000", "١٢", float("inf"), float("nan"), "", [1]])
def test_int_rejects(value: Any) -> None:
    with pytest.raises(UnparseableError, match="zip: Unable to parse"):
        addr(value)


def test_str_coercion() -> None:
    assert Address.from_dict({"city": 5, "zip": 1}).city == "5"
    assert Address.from_dict({"city": True, "zip": 1}).city == "true"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({**DATA, "address": {"city": "a", "zip": "x"}}, "address.zip: Unable to parse 'x' as int"),
        ({**DATA, "tags": ["a", [1]]}, "tags[1]: Unable to parse [1] as str"),
        ({**DATA, "color": "blue"}, "color: Unable to parse 'blue' as Color"),
        ({**DATA, "nick": "x"}, "nick: Unable to parse 'x' as int | None"),
        ({**DATA, "active": "maybe"}, "active: Unable to parse 'maybe' as bool"),
    ],
)
def test_error_paths(data: dict, message: str) -> None:
    with pytest.raises(UnparseableError) as exc:
        User.from_dict(data)
    assert str(exc.value) == message


def test_missing_field() -> None:
    with pytest.raises(UnparseableError, match="zip: field required"):
        Address.from_dict({"city": "a"})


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
    with pytest.raises(UnparseableError, match="m: Unable to parse"):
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
    for _ in range(200_000):
        User.from_dict(DATA)
        try:
            User.from_dict(bad)
        except UnparseableError:
            pass
    # Max RSS in KB; a leak of even a few bytes per call would show here
    assert rss() - before < 2048
