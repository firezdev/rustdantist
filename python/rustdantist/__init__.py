"""Optional Rust core for pydantist.

This package only validates data against a prebuilt schema spec.
Building the spec from type annotations is done by pydantist itself.
"""

from rustdantist._core import (
    K_ANY,
    K_BOOL,
    K_DICT,
    K_FLOAT,
    K_INT,
    K_LIST,
    K_MODEL,
    K_MODELREF,
    K_NONE,
    K_PYFUNC,
    K_STR,
    K_SET,
    K_STRICT,
    K_TUPLE,
    K_UNION,
    SCHEMA_VERSION,
    Validator,
    build,
    setup,
)

__all__ = [
    "K_ANY",
    "K_BOOL",
    "K_DICT",
    "K_FLOAT",
    "K_INT",
    "K_LIST",
    "K_MODEL",
    "K_MODELREF",
    "K_NONE",
    "K_PYFUNC",
    "K_STR",
    "K_SET",
    "K_STRICT",
    "K_TUPLE",
    "K_UNION",
    "SCHEMA_VERSION",
    "Validator",
    "build",
    "setup",
]
