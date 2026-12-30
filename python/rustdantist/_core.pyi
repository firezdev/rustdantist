from typing import Any, Callable, Final

SCHEMA_VERSION: Final[int]

K_ANY: Final[int]
K_STR: Final[int]
K_INT: Final[int]
K_FLOAT: Final[int]
K_BOOL: Final[int]
K_LIST: Final[int]
K_DICT: Final[int]
K_UNION: Final[int]
K_MODEL: Final[int]
K_PYFUNC: Final[int]
K_NONE: Final[int]
K_MODELREF: Final[int]
K_STRICT: Final[int]
K_TUPLE: Final[int]
K_SET: Final[int]

class Validator:
    def validate(self, data: Any, /) -> Any: ...
    def validate_json(self, data: str | bytes, /) -> Any: ...
    def dump(self, obj: Any, /) -> dict[str, Any]: ...

def build(spec: tuple[Any, ...], /) -> Validator: ...
def setup(
    unparseable: Callable[[Any, str], BaseException],
    invalid: Callable[[Any, str], BaseException],
    strict: Callable[[Any, Any], BaseException],
    missing: Callable[[Any], BaseException],
    extra: Callable[[list[Any]], BaseException],
    loads: Callable[[str], Any],
    resolver: Callable[[type], Validator],
    model_base: type,
    /,
) -> None: ...
