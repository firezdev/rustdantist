use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ptr;

use jiter::JsonValue;
use pyo3::exceptions::{PyAttributeError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PySet, PyString, PyTuple, PyType};

/// Bump on any incompatible change of the spec format or of `setup()`
const SCHEMA_VERSION: u32 = 7;

const K_ANY: u8 = 0;
const K_STR: u8 = 1;
const K_INT: u8 = 2;
const K_FLOAT: u8 = 3;
const K_BOOL: u8 = 4;
const K_LIST: u8 = 5;
const K_DICT: u8 = 6;
const K_UNION: u8 = 7;
const K_MODEL: u8 = 8;
const K_PYFUNC: u8 = 9;
const K_NONE: u8 = 10;
const K_MODELREF: u8 = 11;
const K_STRICT: u8 = 12;
const K_TUPLE: u8 = 13;
const K_SET: u8 = 14;

/// Models with more fields map JSON keys through a hash map instead of a linear scan
const LINEAR_FIELD_LOOKUP_MAX: usize = 16;

// JSON value kinds, used for exact matches in unions
const J_NULL: u8 = 1;
const J_BOOL: u8 = 2;
const J_INT: u8 = 4;
const J_FLOAT: u8 = 8;
const J_STR: u8 = 16;

/// unparseable(value, type_name): no conversion rule for the value's type
static UNPARSEABLE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// invalid(value, type_name): a rule exists, but the value is not acceptable
static INVALID: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// strict(value, type_name): strict mode and the value's type doesn't match
static STRICT: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// missing(field_info): a required field is absent; field_info comes from the spec
static MISSING_FIELD: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// extra(keys): the input has keys the model doesn't know (forbid_extra)
static EXTRA_FIELDS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static JSON_LOADS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static RESOLVER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// Base class of all models, for dump() of values that hold models
static MODEL_BASE: PyOnceLock<Py<PyType>> = PyOnceLock::new();

struct Node {
    kind: Kind,
    tname: Py<PyAny>,
    /// Python converter called when the core has no rule for the value's type
    fallback: Option<Py<PyAny>>,
}

struct Field {
    /// Attribute name on the model
    name: Py<PyString>,
    /// Key in the input data (alias or name)
    key: Py<PyString>,
    rkey: String,
    node: Node,
    has_default: bool,
    /// Called for a value when the field is absent, e.g. a fresh list for each instance
    factory: Option<Py<PyAny>>,
    /// Passed to the missing() factory
    info: Py<PyAny>,
}

enum Kind {
    Any,
    Str,
    Int,
    Float,
    Bool,
    NoneT,
    List(Box<Node>),
    Dict(Box<Node>, Box<Node>),
    Union { exact: Vec<Py<PyAny>>, exact_json: u8, options: Vec<Node> },
    Model {
        cls: Py<PyType>,
        fields: Vec<Field>,
        index: HashMap<String, usize>,
        forbid_extra: bool,
        use_setattr: bool,
        /// The class overrides to_dict, so dump() of a nested instance must call it
        custom_dump: bool,
    },
    ModelRef { cls: Py<PyAny>, resolved: PyOnceLock<Py<Validator>> },
    PyFunc { cls: Option<Py<PyAny>>, func: Py<PyAny> },
    /// tuple[X, ...] (one item node) or tuple[X, Y] (a node per position)
    Tuple { items: Vec<Node>, variadic: bool },
    /// set[X] or frozenset[X]
    Set { item: Box<Node>, frozen: bool },
    /// No conversions: the value must be `cls` (or its subclass); container items are checked too
    Strict { cls: Py<PyType>, subclasses: bool, items: StrictItems },
}

/// Items a strict node checks, by the container type
enum StrictItems {
    None,
    /// list, set, frozenset and tuple[X, ...]: every item
    Each(Box<Node>),
    /// tuple[X, Y]: a node per position, and the length must match
    Fixed(Vec<Node>),
    /// dict: keys and values
    Dict(Box<Node>, Box<Node>),
}

/// Outcome of a conversion attempt
enum Res<'py> {
    Value(Bound<'py, PyAny>),
    /// No conversion rule for the value's type
    NoRule,
    /// A rule exists, but the value is not acceptable
    Invalid,
    /// Strict mode: the value's type doesn't match
    WrongType,
}

use Res::{Invalid, NoRule, Value, WrongType};

type Conv<'py> = PyResult<Res<'py>>;

fn not_set_up() -> PyErr {
    PyTypeError::new_err("rustdantist.setup() must be called before validation")
}

// ---------- errors ----------

#[cold]
#[inline(never)]
fn raise_from<'py>(py: Python<'py>, factory: &PyOnceLock<Py<PyAny>>, args: PyResult<Bound<'py, PyTuple>>) -> PyErr {
    let Some(f) = factory.get(py) else { return not_set_up() };
    let args = match args {
        Ok(a) => a,
        Err(e) => return e,
    };
    match f.bind(py).call1(args) {
        Ok(exc) => PyErr::from_value(exc),
        Err(e) => e,
    }
}

#[cold]
#[inline(never)]
fn conversion_error<'py>(py: Python<'py>, res: &Res<'py>, node: &Node, value: &Bound<'py, PyAny>) -> PyErr {
    let factory = match res {
        NoRule => &UNPARSEABLE,
        WrongType => &STRICT,
        _ => &INVALID,
    };
    raise_from(py, factory, PyTuple::new(py, [value.clone(), node.tname.bind(py).clone()]))
}

#[cold]
fn missing_error<'py>(py: Python<'py>, info: &Py<PyAny>) -> PyErr {
    raise_from(py, &MISSING_FIELD, PyTuple::new(py, [info.bind(py)]))
}

#[cold]
fn extra_error<'py>(py: Python<'py>, keys: Vec<Bound<'py, PyAny>>) -> PyErr {
    match PyList::new(py, keys) {
        Ok(list) => raise_from(py, &EXTRA_FIELDS, PyTuple::new(py, [list])),
        Err(e) => e,
    }
}

/// Prepends a location (field name or index) to the error's `path` tuple, if it has one
#[cold]
#[inline(never)]
fn add_path(py: Python<'_>, err: PyErr, loc: &Bound<'_, PyAny>) -> PyErr {
    let value = err.value(py);
    if let Ok(path) = value.getattr(intern!(py, "path")) {
        if let Ok(path) = path.cast::<PyTuple>() {
            let mut items = Vec::with_capacity(path.len() + 1);
            items.push(loc.clone());
            items.extend(path.iter());
            if let Ok(new_path) = PyTuple::new(py, items) {
                let _ = value.setattr(intern!(py, "path"), new_path);
            }
        }
    }
    err
}

#[cold]
fn index_path(py: Python<'_>, err: PyErr, i: usize) -> PyErr {
    // Converting usize to a Python int cannot fail
    let Ok(idx) = i.into_pyobject(py);
    add_path(py, err, idx.as_any())
}

// ---------- string parsing (shared by Python and JSON inputs) ----------

#[inline]
fn strip(s: &str) -> &str {
    // Same set as Python's str.strip(): Unicode whitespace plus \x1c-\x1f
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

#[inline]
fn str_to_int<'py>(py: Python<'py>, s: &str) -> Conv<'py> {
    let text = strip(s);
    let bytes = text.as_bytes();
    let (neg, digits) = match bytes.first() {
        Some(b'-') => (true, &bytes[1..]),
        Some(b'+') => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    // ASCII digits only: rejects "1_000", "1.5" and non-latin digits
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return Ok(Invalid);
    }
    if digits.len() <= 18 {
        let mut x: i64 = 0;
        for d in digits {
            x = x * 10 + (d - b'0') as i64;
        }
        return Ok(Value(if neg { -x } else { x }.into_pyobject(py)?.into_any()));
    }
    Ok(Value(py.get_type::<PyInt>().call1((text,))?))
}

#[inline]
fn str_to_float<'py>(py: Python<'py>, s: &str) -> Res<'py> {
    match strip(s).parse::<f64>() {
        Ok(d) => Value(PyFloat::new(py, d).into_any()),
        Err(_) => Invalid,
    }
}

const TRUE_WORDS: [&str; 7] = ["true", "t", "yes", "y", "on", "+", "1"];
const FALSE_WORDS: [&str; 7] = ["false", "f", "no", "n", "off", "-", "0"];

#[inline]
fn py_bool(py: Python<'_>, b: bool) -> Res<'_> {
    Value(PyBool::new(py, b).to_owned().into_any())
}

#[inline]
fn str_to_bool<'py>(py: Python<'py>, s: &str) -> Res<'py> {
    let text = strip(s);
    if TRUE_WORDS.iter().any(|w| text.eq_ignore_ascii_case(w)) {
        return py_bool(py, true);
    }
    if FALSE_WORDS.iter().any(|w| text.eq_ignore_ascii_case(w)) {
        return py_bool(py, false);
    }
    Invalid
}

#[inline]
fn bool_str(py: Python<'_>, b: bool) -> Res<'_> {
    let s = if b { intern!(py, "true") } else { intern!(py, "false") };
    Value(s.clone().into_any())
}

#[inline]
fn whole_float_to_int(py: Python<'_>, d: f64) -> Conv<'_> {
    if !d.is_finite() || d != d.floor() {
        return Ok(Invalid);
    }
    unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyLong_FromDouble(d)) }.map(Value)
}

// ---------- scalar conversions from Python objects ----------

#[inline]
fn conv_str<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> Conv<'py> {
    if let Ok(b) = v.cast_exact::<PyBool>() {
        return Ok(bool_str(py, b.is_true()));
    }
    if v.is_exact_instance_of::<PyInt>() || v.is_exact_instance_of::<PyFloat>() {
        return Ok(Value(v.str()?.into_any()));
    }
    Ok(NoRule)
}

#[inline]
fn conv_int<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> Conv<'py> {
    if let Ok(b) = v.cast_exact::<PyBool>() {
        return Ok(Value((b.is_true() as i64).into_pyobject(py)?.into_any()));
    }
    if let Ok(f) = v.cast_exact::<PyFloat>() {
        return whole_float_to_int(py, f.value());
    }
    if let Ok(s) = v.cast_exact::<PyString>() {
        return str_to_int(py, s.to_str()?);
    }
    Ok(NoRule)
}

#[inline]
fn conv_float<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> Conv<'py> {
    if let Ok(b) = v.cast_exact::<PyBool>() {
        return Ok(Value(PyFloat::new(py, if b.is_true() { 1.0 } else { 0.0 }).into_any()));
    }
    if v.is_exact_instance_of::<PyInt>() {
        // Too large for a float
        return Ok(match v.extract::<f64>() {
            Ok(d) => Value(PyFloat::new(py, d).into_any()),
            Err(_) => Invalid,
        });
    }
    if let Ok(s) = v.cast_exact::<PyString>() {
        return Ok(str_to_float(py, s.to_str()?));
    }
    Ok(NoRule)
}

#[inline]
fn conv_bool<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> Conv<'py> {
    if v.is_exact_instance_of::<PyInt>() {
        return Ok(match v.extract::<i64>() {
            Ok(0) => py_bool(py, false),
            Ok(1) => py_bool(py, true),
            _ => Invalid,
        });
    }
    if let Ok(f) = v.cast_exact::<PyFloat>() {
        let d = f.value();
        return Ok(if d == 0.0 || d == 1.0 { py_bool(py, d == 1.0) } else { Invalid });
    }
    if let Ok(s) = v.cast_exact::<PyString>() {
        return Ok(str_to_bool(py, s.to_str()?));
    }
    Ok(NoRule)
}

/// True when `x` already has the node's type and can be reused as is
#[inline]
fn already_valid(node: &Node, x: *mut ffi::PyObject) -> bool {
    unsafe {
        match node.kind {
            Kind::Any => true,
            Kind::Str => ffi::PyUnicode_CheckExact(x) != 0,
            Kind::Int => ffi::PyLong_CheckExact(x) != 0,
            Kind::Float => ffi::PyFloat_CheckExact(x) != 0,
            Kind::Bool => ffi::PyBool_Check(x) != 0,
            _ => false,
        }
    }
}

/// UTF-8 view of an exact str without creating a Bound (no refcount traffic)
#[inline(always)]
unsafe fn utf8_of<'a>(py: Python<'_>, x: *mut ffi::PyObject) -> PyResult<&'a str> {
    let mut len: ffi::Py_ssize_t = 0;
    let p = ffi::PyUnicode_AsUTF8AndSize(x, &mut len);
    if p.is_null() {
        return Err(PyErr::fetch(py));
    }
    Ok(std::str::from_utf8_unchecked(std::slice::from_raw_parts(p as *const u8, len as usize)))
}

/// Fast path for container items: reuse values of the right type and parse strings
/// into scalars directly. Returns None when the generic path has to decide (incl. errors).
#[inline(always)]
unsafe fn fast_item<'py>(py: Python<'py>, node: &Node, x: *mut ffi::PyObject) -> PyResult<Option<Bound<'py, PyAny>>> {
    if already_valid(node, x) {
        return Ok(Some(Bound::from_borrowed_ptr(py, x)));
    }
    if ffi::PyUnicode_CheckExact(x) == 0 {
        return Ok(None);
    }
    let r = match node.kind {
        Kind::Int => str_to_int(py, utf8_of(py, x)?)?,
        Kind::Float => str_to_float(py, utf8_of(py, x)?),
        Kind::Bool => str_to_bool(py, utf8_of(py, x)?),
        _ => return Ok(None),
    };
    Ok(match r {
        Value(y) => Some(y),
        _ => None,
    })
}

// ---------- containers from Python objects ----------

/// JSON string -> parsed object, or None if it is not valid JSON
fn json_loads<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let loads = JSON_LOADS.get(py).ok_or_else(not_set_up)?;
    match loads.bind(py).call1((v,)) {
        Ok(r) => Ok(Some(r)),
        Err(e) if e.is_instance_of::<PyValueError>(py) => Ok(None),
        Err(e) => Err(e),
    }
}

fn conv_list<'py>(py: Python<'py>, item: &Node, v: &Bound<'py, PyAny>) -> Conv<'py> {
    let owned;
    let list = if let Ok(l) = v.cast_exact::<PyList>() {
        l
    } else if v.is_exact_instance_of::<PyString>() {
        owned = match json_loads(py, v)? {
            Some(x) => x,
            None => return Ok(Invalid),
        };
        match owned.cast_exact::<PyList>() {
            Ok(l) => l,
            Err(_) => return Ok(Invalid),
        }
    } else {
        return Ok(NoRule);
    };

    let n = list.len();
    if matches!(item.kind, Kind::Any) {
        return Ok(Value(list.get_slice(0, n).into_any()));
    }
    let src = list.as_ptr();
    unsafe {
        let out_ptr = ffi::PyList_New(n as ffi::Py_ssize_t);
        // Owns the new list; slots not yet filled are NULL, which list dealloc tolerates
        let out = Bound::from_owned_ptr_or_err(py, out_ptr)?;
        for i in 0..n {
            // Python converters may mutate the input list while we iterate
            if i >= ffi::PyList_GET_SIZE(src) as usize {
                return Err(PyRuntimeError::new_err("list changed size during validation"));
            }
            let x = ffi::PyList_GET_ITEM(src, i as ffi::Py_ssize_t);
            if let Some(y) = fast_item(py, item, x)? {
                ffi::PyList_SET_ITEM(out_ptr, i as ffi::Py_ssize_t, y.into_ptr());
                continue;
            }
            let xb = Bound::from_borrowed_ptr(py, x);
            match validate(py, item, &xb) {
                Ok(y) => ffi::PyList_SET_ITEM(out_ptr, i as ffi::Py_ssize_t, y.into_ptr()),
                Err(e) => return Err(index_path(py, e, i)),
            }
        }
        Ok(Value(out))
    }
}

fn conv_dict<'py>(py: Python<'py>, key: &Node, item: &Node, v: &Bound<'py, PyAny>) -> Conv<'py> {
    let owned;
    let dict = if let Ok(d) = v.cast_exact::<PyDict>() {
        d
    } else if v.is_exact_instance_of::<PyString>() {
        owned = match json_loads(py, v)? {
            Some(x) => x,
            None => return Ok(Invalid),
        };
        match owned.cast_exact::<PyDict>() {
            Ok(d) => d,
            Err(_) => return Ok(Invalid),
        }
    } else {
        return Ok(NoRule);
    };

    let out = PyDict::new(py);
    let (mut pos, mut kp, mut vp): (ffi::Py_ssize_t, *mut ffi::PyObject, *mut ffi::PyObject) =
        (0, ptr::null_mut(), ptr::null_mut());
    // PyDict_Next with borrowed references avoids the iterator's per-item overhead
    while unsafe { ffi::PyDict_Next(dict.as_ptr(), &mut pos, &mut kp, &mut vp) } != 0 {
        let k = unsafe { Bound::from_borrowed_ptr(py, kp) };
        let nk = match unsafe { fast_item(py, key, kp)? } {
            Some(y) => y,
            None => validate(py, key, &k).map_err(|e| add_path(py, e, &k))?,
        };
        let nx = match unsafe { fast_item(py, item, vp)? } {
            Some(y) => y,
            None => {
                let x = unsafe { Bound::from_borrowed_ptr(py, vp) };
                validate(py, item, &x).map_err(|e| add_path(py, e, &k))?
            }
        };
        out.set_item(nk, nx)?;
    }
    // Two keys collapsed into one after conversion, e.g. "1" and "01" -> 1
    if out.len() != dict.len() {
        return Ok(Invalid);
    }
    Ok(Value(out.into_any()))
}

/// Same message as pydantist's tuple converter
#[cold]
fn tuple_length_error(expected: usize, got: usize) -> PyErr {
    PyValueError::new_err(format!("tuple length mismatch: expected {expected}, got {got}"))
}

/// Validates items into a new tuple; a fixed tuple needs one item per node
fn tuple_from<'py>(py: Python<'py>, items: &[Node], variadic: bool, src: &[Bound<'py, PyAny>]) -> Conv<'py> {
    if !variadic && src.len() != items.len() {
        return Err(tuple_length_error(items.len(), src.len()));
    }
    let mut out = Vec::with_capacity(src.len());
    for (i, x) in src.iter().enumerate() {
        let node = if variadic { &items[0] } else { &items[i] };
        out.push(validate(py, node, x).map_err(|e| index_path(py, e, i))?);
    }
    Ok(Value(PyTuple::new(py, out)?.into_any()))
}

fn conv_tuple<'py>(py: Python<'py>, items: &[Node], variadic: bool, v: &Bound<'py, PyAny>) -> Conv<'py> {
    // Same sources as the Python rules: list and tuple
    let src: Vec<Bound<'py, PyAny>> = if let Ok(t) = v.cast_exact::<PyTuple>() {
        if variadic && matches!(items[0].kind, Kind::Any) {
            return Ok(Value(v.clone()));
        }
        t.iter().collect()
    } else if let Ok(l) = v.cast_exact::<PyList>() {
        l.iter().collect()
    } else {
        return Ok(NoRule);
    };
    tuple_from(py, items, variadic, &src)
}

fn set_from<'py>(py: Python<'py>, item: &Node, frozen: bool, src: Vec<Bound<'py, PyAny>>, with_path: bool) -> Conv<'py> {
    let mut out = Vec::with_capacity(src.len());
    for (i, x) in src.iter().enumerate() {
        let y = validate(py, item, x).map_err(|e| if with_path { index_path(py, e, i) } else { e })?;
        out.push(y);
    }
    // An unhashable item raises TypeError here, like set() in the Python rules
    Ok(Value(if frozen { PyFrozenSet::new(py, out)?.into_any() } else { PySet::new(py, out)?.into_any() }))
}

fn conv_set<'py>(py: Python<'py>, item: &Node, frozen: bool, v: &Bound<'py, PyAny>) -> Conv<'py> {
    let exact = if frozen { v.is_exact_instance_of::<PyFrozenSet>() } else { v.is_exact_instance_of::<PySet>() };
    if exact && matches!(item.kind, Kind::Any) {
        return Ok(Value(v.clone()));
    }
    // Same sources as the Python rules: list, tuple, set and frozenset; an index is a path only in ordered ones
    let (src, ordered): (Vec<Bound<'py, PyAny>>, bool) = if let Ok(l) = v.cast_exact::<PyList>() {
        (l.iter().collect(), true)
    } else if let Ok(t) = v.cast_exact::<PyTuple>() {
        (t.iter().collect(), true)
    } else if v.is_exact_instance_of::<PySet>() || v.is_exact_instance_of::<PyFrozenSet>() {
        (v.try_iter()?.collect::<PyResult<_>>()?, false)
    } else {
        return Ok(NoRule);
    };
    set_from(py, item, frozen, src, ordered)
}

fn conv_union<'py>(py: Python<'py>, exact: &[Py<PyAny>], options: &[Node], v: &Bound<'py, PyAny>) -> Conv<'py> {
    // Exact type first, so "5" stays a str for int | str
    let tp = v.get_type().as_ptr();
    if exact.iter().any(|t| t.as_ptr() == tp) {
        return Ok(Value(v.clone()));
    }
    for opt in options {
        // validate_res reports a failed option without creating a Python exception
        match validate_res(py, opt, v) {
            Ok(Value(r)) => return Ok(Value(r)),
            Ok(_) => continue,
            Err(e) if e.is_instance_of::<PyValueError>(py) => continue,
            Err(e) => return Err(e),
        }
    }
    // Same as pure-Python pydantist: no option accepted the value
    Ok(NoRule)
}

/// Creates an instance without calling __init__, plus its __dict__ when fields go there
fn new_instance<'py>(py: Python<'py>, cls: &Py<PyType>, use_setattr: bool) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyDict>>)> {
    let obj = unsafe {
        let tp = cls.as_ptr() as *mut ffi::PyTypeObject;
        let new = (*tp).tp_new.ok_or_else(|| PyTypeError::new_err("type has no tp_new"))?;
        Bound::from_owned_ptr_or_err(py, new(tp, PyTuple::empty(py).as_ptr(), ptr::null_mut()))?
    };
    // Fill the instance's own dict: replacing __dict__ breaks attribute lookup on 3.13
    let values = if use_setattr {
        None
    } else {
        Some(unsafe {
            Bound::from_owned_ptr_or_err(py, ffi::PyObject_GenericGetDict(obj.as_ptr(), ptr::null_mut()))?
                .cast_into_unchecked::<PyDict>()
        })
    };
    Ok((obj, values))
}

fn set_field<'py>(obj: &Bound<'py, PyAny>, values: &Option<Bound<'py, PyDict>>, name: &Bound<'py, PyString>, value: Bound<'py, PyAny>) -> PyResult<()> {
    match values {
        Some(d) => d.set_item(name, value),
        None => obj.setattr(name, value),
    }
}

/// A field missing from the input: a value from its factory, the class default, or an error
fn absent_field<'py>(py: Python<'py>, f: &Field, obj: &Bound<'py, PyAny>, values: &Option<Bound<'py, PyDict>>) -> PyResult<()> {
    let name = f.name.bind(py);
    if let Some(factory) = &f.factory {
        let value = factory.bind(py).call0().map_err(|e| add_path(py, e, name.as_any()))?;
        return set_field(obj, values, name, value);
    }
    if f.has_default {
        // Read from the class attribute, like an instance created by __init__
        return Ok(());
    }
    Err(missing_error(py, &f.info))
}

fn is_instance_of(v: &Bound<'_, PyAny>, cls: &Py<PyType>) -> bool {
    unsafe { ffi::PyObject_TypeCheck(v.as_ptr(), cls.as_ptr() as *mut ffi::PyTypeObject) != 0 }
}

struct ModelSpec<'a> {
    cls: &'a Py<PyType>,
    fields: &'a [Field],
    index: &'a HashMap<String, usize>,
    forbid_extra: bool,
    use_setattr: bool,
    custom_dump: bool,
}

fn model_spec(node: &Node) -> PyResult<ModelSpec<'_>> {
    match &node.kind {
        Kind::Model { cls, fields, index, forbid_extra, use_setattr, custom_dump } => Ok(ModelSpec {
            cls,
            fields,
            index,
            forbid_extra: *forbid_extra,
            use_setattr: *use_setattr,
            custom_dump: *custom_dump,
        }),
        _ => Err(PyTypeError::new_err("not a model validator")),
    }
}

fn conv_model<'py>(py: Python<'py>, m: &ModelSpec<'_>, v: &Bound<'py, PyAny>) -> Conv<'py> {
    if is_instance_of(v, m.cls) {
        return Ok(Value(v.clone()));
    }
    match v.cast::<PyDict>() {
        Ok(d) => dict_model(py, m, d),
        Err(_) => {
            // JSON text, like pydantist's str/bytes -> model rules
            let text: &[u8] = if let Ok(s) = v.cast_exact::<PyString>() {
                s.to_str()?.as_bytes()
            } else if let Ok(b) = v.cast_exact::<PyBytes>() {
                b.as_bytes()
            } else {
                return Ok(NoRule);
            };
            match JsonValue::parse(text, true) {
                Ok(parsed @ JsonValue::Object(_)) => json_model(py, m, &parsed),
                _ => Ok(Invalid),
            }
        }
    }
}

/// Builds a model from a dict, without the instance and JSON text shortcuts of conv_model
fn dict_model<'py>(py: Python<'py>, m: &ModelSpec<'_>, data: &Bound<'py, PyDict>) -> Conv<'py> {
    if m.forbid_extra {
        // Checked before converting anything, like the pure-Python path
        let mut extra = Vec::new();
        for (k, _) in data.iter() {
            let known = match k.cast_exact::<PyString>() {
                Ok(s) => find_field(m.fields, m.index, s.to_str()?).is_some(),
                Err(_) => false,
            };
            if !known {
                extra.push(k);
            }
        }
        if !extra.is_empty() {
            return Err(extra_error(py, extra));
        }
    }
    let (obj, values) = new_instance(py, m.cls, m.use_setattr)?;
    for f in m.fields {
        let name = f.name.bind(py);
        let Some(x) = data.get_item(f.key.bind(py))? else {
            absent_field(py, f, &obj, &values)?;
            continue;
        };
        let y = validate(py, &f.node, &x).map_err(|e| add_path(py, e, name.as_any()))?;
        set_field(&obj, &values, name, y)?;
    }
    Ok(Value(obj))
}

fn resolve_ref<'a>(py: Python<'_>, cls: &Py<PyAny>, resolved: &'a PyOnceLock<Py<Validator>>) -> PyResult<&'a Py<Validator>> {
    // Resolved lazily, so models may reference themselves or be declared later
    resolved.get_or_try_init(py, || -> PyResult<Py<Validator>> {
        RESOLVER.get(py).ok_or_else(not_set_up)?.call1(py, (cls,))?.extract(py).map_err(Into::into)
    })
}

// ---------- dispatcher for Python objects ----------

/// Strict mode: no conversions, only a type check of the value and of container items
fn conv_strict<'py>(py: Python<'py>, cls: &Py<PyType>, subclasses: bool, items: &StrictItems, v: &Bound<'py, PyAny>) -> Conv<'py> {
    let tp = v.get_type();
    let ok = tp.as_ptr() == cls.as_ptr() || (subclasses && tp.is_subclass(cls.bind(py))?);
    if !ok {
        return Ok(WrongType);
    }
    // Items are only checked: the value is returned as is, like pydantist's strict mode
    match items {
        StrictItems::None => {}
        StrictItems::Each(item) => {
            // An index is a path only in ordered containers
            let ordered = v.cast::<PyList>().is_ok() || v.cast::<PyTuple>().is_ok();
            for (i, x) in v.try_iter()?.enumerate() {
                validate(py, item, &x?).map_err(|e| if ordered { index_path(py, e, i) } else { e })?;
            }
        }
        StrictItems::Fixed(nodes) => {
            let t = v.cast::<PyTuple>()?;
            if t.len() != nodes.len() {
                return Ok(WrongType);
            }
            for (i, (x, node)) in t.iter().zip(nodes).enumerate() {
                validate(py, node, &x).map_err(|e| index_path(py, e, i))?;
            }
        }
        StrictItems::Dict(key, item) => {
            let (mut pos, mut kp, mut vp): (ffi::Py_ssize_t, *mut ffi::PyObject, *mut ffi::PyObject) =
                (0, ptr::null_mut(), ptr::null_mut());
            let dict = v.cast::<PyDict>()?;
            while unsafe { ffi::PyDict_Next(dict.as_ptr(), &mut pos, &mut kp, &mut vp) } != 0 {
                // Strong references: Python converters of non-strict items may change the dict
                let (k, x) = unsafe { (Bound::from_borrowed_ptr(py, kp), Bound::from_borrowed_ptr(py, vp)) };
                validate(py, key, &k).map_err(|e| add_path(py, e, &k))?;
                validate(py, item, &x).map_err(|e| add_path(py, e, &k))?;
            }
        }
    }
    Ok(Value(v.clone()))
}

/// Converts without raising for a failure of this node itself
fn validate_res<'py>(py: Python<'py>, node: &Node, v: &Bound<'py, PyAny>) -> Conv<'py> {
    let r = match &node.kind {
        Kind::Any => return Ok(Value(v.clone())),
        Kind::Str => {
            if v.is_exact_instance_of::<PyString>() {
                return Ok(Value(v.clone()));
            }
            conv_str(py, v)?
        }
        Kind::Int => {
            if v.is_exact_instance_of::<PyInt>() {
                return Ok(Value(v.clone()));
            }
            conv_int(py, v)?
        }
        Kind::Float => {
            if v.is_exact_instance_of::<PyFloat>() {
                return Ok(Value(v.clone()));
            }
            conv_float(py, v)?
        }
        Kind::Bool => {
            if v.is_exact_instance_of::<PyBool>() {
                return Ok(Value(v.clone()));
            }
            conv_bool(py, v)?
        }
        Kind::NoneT => {
            if v.is_none() {
                return Ok(Value(v.clone()));
            }
            NoRule
        }
        Kind::List(item) => conv_list(py, item, v)?,
        Kind::Dict(key, item) => conv_dict(py, key, item, v)?,
        Kind::Tuple { items, variadic } => conv_tuple(py, items, *variadic, v)?,
        Kind::Set { item, frozen } => conv_set(py, item, *frozen, v)?,
        Kind::Union { exact, options, .. } => conv_union(py, exact, options, v)?,
        Kind::Model { .. } => conv_model(py, &model_spec(node)?, v)?,
        Kind::ModelRef { cls, resolved } => {
            let validator = resolve_ref(py, cls, resolved)?;
            conv_model(py, &model_spec(&validator.get().root)?, v)?
        }
        Kind::PyFunc { cls, func } => {
            if let Some(c) = cls {
                if v.get_type().as_ptr() == c.as_ptr() {
                    return Ok(Value(v.clone()));
                }
            }
            return func.bind(py).call1((v,)).map(Value);
        }
        Kind::Strict { cls, subclasses, items } => return conv_strict(py, cls, *subclasses, items, v),
    };
    if let (NoRule, Some(fallback)) = (&r, &node.fallback) {
        return fallback.bind(py).call1((v,)).map(Value);
    }
    Ok(r)
}

// Inlined into callers, so hot loops pay for a single call into validate_res
#[inline(always)]
fn validate<'py>(py: Python<'py>, node: &Node, v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    match validate_res(py, node, v)? {
        Value(x) => Ok(x),
        other => Err(conversion_error(py, &other, node, v)),
    }
}

// ---------- JSON input ----------

fn json_kind(j: &JsonValue<'_>) -> u8 {
    match j {
        JsonValue::Null => J_NULL,
        JsonValue::Bool(_) => J_BOOL,
        JsonValue::Int(_) | JsonValue::BigInt(_) => J_INT,
        JsonValue::Float(_) => J_FLOAT,
        JsonValue::Str(_) => J_STR,
        JsonValue::Array(_) | JsonValue::Object(_) => 0,
    }
}

fn big_int<'py>(py: Python<'py>, digits: &str) -> PyResult<Bound<'py, PyAny>> {
    py.get_type::<PyInt>().call1((digits,))
}

/// Plain conversion of a JSON value to Python objects, like json.loads
fn json_to_py<'py>(py: Python<'py>, j: &JsonValue<'_>) -> PyResult<Bound<'py, PyAny>> {
    Ok(match j {
        JsonValue::Null => py.None().into_bound(py),
        JsonValue::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        JsonValue::Int(i) => i.into_pyobject(py)?.into_any(),
        JsonValue::BigInt(b) => big_int(py, &b.to_string())?,
        JsonValue::Float(f) => PyFloat::new(py, *f).into_any(),
        JsonValue::Str(s) => PyString::new(py, s).into_any(),
        JsonValue::Array(items) => {
            let list = PyList::empty(py);
            for x in items.iter() {
                list.append(json_to_py(py, x)?)?;
            }
            list.into_any()
        }
        JsonValue::Object(pairs) => {
            let dict = PyDict::new(py);
            for (k, x) in pairs.iter() {
                dict.set_item(PyString::new(py, k), json_to_py(py, x)?)?;
            }
            dict.into_any()
        }
    })
}

/// Parses a JSON string nested inside JSON (e.g. "[1, 2]" for a list field)
fn parse_nested(s: &str) -> Option<JsonValue<'_>> {
    JsonValue::parse(s.as_bytes(), true).ok()
}

fn json_list<'py>(py: Python<'py>, item: &Node, j: &JsonValue<'_>) -> Conv<'py> {
    let nested;
    let items = match j {
        JsonValue::Array(a) => a,
        JsonValue::Str(s) => {
            nested = match parse_nested(s) {
                Some(v) => v,
                None => return Ok(Invalid),
            };
            match &nested {
                JsonValue::Array(a) => a,
                _ => return Ok(Invalid),
            }
        }
        _ => return Ok(NoRule),
    };
    unsafe {
        let out_ptr = ffi::PyList_New(items.len() as ffi::Py_ssize_t);
        let out = Bound::from_owned_ptr_or_err(py, out_ptr)?;
        for (i, x) in items.iter().enumerate() {
            match validate_json(py, item, x) {
                Ok(y) => ffi::PyList_SET_ITEM(out_ptr, i as ffi::Py_ssize_t, y.into_ptr()),
                Err(e) => return Err(index_path(py, e, i)),
            }
        }
        Ok(Value(out))
    }
}

fn json_dict<'py>(py: Python<'py>, key: &Node, item: &Node, j: &JsonValue<'_>) -> Conv<'py> {
    let nested;
    let pairs = match j {
        JsonValue::Object(p) => p,
        JsonValue::Str(s) => {
            nested = match parse_nested(s) {
                Some(v) => v,
                None => return Ok(Invalid),
            };
            match &nested {
                JsonValue::Object(p) => p,
                _ => return Ok(Invalid),
            }
        }
        _ => return Ok(NoRule),
    };
    let out = PyDict::new(py);
    for (k, x) in pairs.iter() {
        let key_json = JsonValue::Str(Cow::Borrowed(k.as_ref()));
        let loc = || PyString::new(py, k).into_any();
        let nk = validate_json(py, key, &key_json).map_err(|e| add_path(py, e, &loc()))?;
        let nx = validate_json(py, item, x).map_err(|e| add_path(py, e, &loc()))?;
        out.set_item(nk, nx)?;
    }
    if out.len() != pairs.len() {
        // JSON may repeat a key (the last one wins, like json.loads); only real collisions are errors
        let distinct: HashSet<&str> = pairs.iter().map(|(k, _)| k.as_ref()).collect();
        if out.len() != distinct.len() {
            return Ok(Invalid);
        }
    }
    Ok(Value(out.into_any()))
}

fn json_tuple<'py>(py: Python<'py>, items: &[Node], variadic: bool, j: &JsonValue<'_>) -> Conv<'py> {
    let JsonValue::Array(a) = j else { return Ok(NoRule) };
    if !variadic && a.len() != items.len() {
        return Err(tuple_length_error(items.len(), a.len()));
    }
    let mut out = Vec::with_capacity(a.len());
    for (i, x) in a.iter().enumerate() {
        let node = if variadic { &items[0] } else { &items[i] };
        out.push(validate_json(py, node, x).map_err(|e| index_path(py, e, i))?);
    }
    Ok(Value(PyTuple::new(py, out)?.into_any()))
}

fn json_set<'py>(py: Python<'py>, item: &Node, frozen: bool, j: &JsonValue<'_>) -> Conv<'py> {
    let JsonValue::Array(a) = j else { return Ok(NoRule) };
    let mut out = Vec::with_capacity(a.len());
    for (i, x) in a.iter().enumerate() {
        out.push(validate_json(py, item, x).map_err(|e| index_path(py, e, i))?);
    }
    Ok(Value(if frozen { PyFrozenSet::new(py, out)?.into_any() } else { PySet::new(py, out)?.into_any() }))
}

fn json_union<'py>(py: Python<'py>, exact_json: u8, options: &[Node], j: &JsonValue<'_>) -> Conv<'py> {
    if exact_json & json_kind(j) != 0 {
        return json_to_py(py, j).map(Value);
    }
    for opt in options {
        match validate_json_res(py, opt, j) {
            Ok(Value(r)) => return Ok(Value(r)),
            Ok(_) => continue,
            Err(e) if e.is_instance_of::<PyValueError>(py) => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(NoRule)
}

fn find_field(fields: &[Field], index: &HashMap<String, usize>, key: &str) -> Option<usize> {
    if fields.len() <= LINEAR_FIELD_LOOKUP_MAX {
        fields.iter().position(|f| f.rkey == key)
    } else {
        index.get(key).copied()
    }
}

fn json_model<'py>(py: Python<'py>, m: &ModelSpec<'_>, j: &JsonValue<'_>) -> Conv<'py> {
    let nested;
    let pairs = match j {
        JsonValue::Object(p) => p,
        // A model passed as a JSON string inside JSON
        JsonValue::Str(s) => {
            nested = match parse_nested(s) {
                Some(v) => v,
                None => return Ok(Invalid),
            };
            match &nested {
                JsonValue::Object(p) => p,
                _ => return Ok(Invalid),
            }
        }
        _ => return Ok(NoRule),
    };
    // One pass over the JSON keys; a repeated key overrides the earlier one, like json.loads
    let mut found: Vec<Option<&JsonValue<'_>>> = vec![None; m.fields.len()];
    let mut extra = Vec::new();
    let mut seen_extra = HashSet::new();
    for (k, x) in pairs.iter() {
        match find_field(m.fields, m.index, k) {
            Some(i) => found[i] = Some(x),
            // Unique, in order of first appearance, like the keys of json.loads' dict
            None if m.forbid_extra && seen_extra.insert(k.as_ref()) => extra.push(PyString::new(py, k).into_any()),
            None => {}
        }
    }
    if !extra.is_empty() {
        return Err(extra_error(py, extra));
    }
    let (obj, values) = new_instance(py, m.cls, m.use_setattr)?;
    for (f, x) in m.fields.iter().zip(found) {
        let name = f.name.bind(py);
        let Some(x) = x else {
            absent_field(py, f, &obj, &values)?;
            continue;
        };
        let y = validate_json(py, &f.node, x).map_err(|e| add_path(py, e, name.as_any()))?;
        set_field(&obj, &values, name, y)?;
    }
    Ok(Value(obj))
}

/// JSON counterpart of validate_res: same rules, without building Python dicts and lists first
fn validate_json_res<'py>(py: Python<'py>, node: &Node, j: &JsonValue<'_>) -> Conv<'py> {
    let r = match &node.kind {
        Kind::Any => return json_to_py(py, j).map(Value),
        Kind::Str => match j {
            JsonValue::Str(s) => return Ok(Value(PyString::new(py, s).into_any())),
            JsonValue::Bool(b) => bool_str(py, *b),
            JsonValue::Int(i) => Value(PyString::new(py, &i.to_string()).into_any()),
            JsonValue::BigInt(b) => Value(PyString::new(py, &b.to_string()).into_any()),
            // str(float) formatting must match the Python path
            JsonValue::Float(f) => Value(PyFloat::new(py, *f).str()?.into_any()),
            _ => NoRule,
        },
        Kind::Int => match j {
            JsonValue::Int(i) => return Ok(Value(i.into_pyobject(py)?.into_any())),
            JsonValue::BigInt(b) => Value(big_int(py, &b.to_string())?),
            JsonValue::Float(f) => whole_float_to_int(py, *f)?,
            JsonValue::Bool(b) => Value((*b as i64).into_pyobject(py)?.into_any()),
            JsonValue::Str(s) => str_to_int(py, s)?,
            _ => NoRule,
        },
        Kind::Float => match j {
            JsonValue::Float(f) => return Ok(Value(PyFloat::new(py, *f).into_any())),
            JsonValue::Int(i) => Value(PyFloat::new(py, *i as f64).into_any()),
            JsonValue::BigInt(b) => match big_int(py, &b.to_string())?.extract::<f64>() {
                Ok(d) => Value(PyFloat::new(py, d).into_any()),
                Err(_) => Invalid,
            },
            JsonValue::Bool(b) => Value(PyFloat::new(py, if *b { 1.0 } else { 0.0 }).into_any()),
            JsonValue::Str(s) => str_to_float(py, s),
            _ => NoRule,
        },
        Kind::Bool => match j {
            JsonValue::Bool(b) => return Ok(py_bool(py, *b)),
            JsonValue::Int(0) => py_bool(py, false),
            JsonValue::Int(1) => py_bool(py, true),
            JsonValue::Int(_) | JsonValue::BigInt(_) => Invalid,
            JsonValue::Float(f) if *f == 0.0 || *f == 1.0 => py_bool(py, *f == 1.0),
            JsonValue::Float(_) => Invalid,
            JsonValue::Str(s) => str_to_bool(py, s),
            _ => NoRule,
        },
        Kind::NoneT => match j {
            JsonValue::Null => return Ok(Value(py.None().into_bound(py))),
            _ => NoRule,
        },
        Kind::List(item) => json_list(py, item, j)?,
        Kind::Dict(key, item) => json_dict(py, key, item, j)?,
        Kind::Tuple { items, variadic } => json_tuple(py, items, *variadic, j)?,
        Kind::Set { item, frozen } => json_set(py, item, *frozen, j)?,
        Kind::Union { exact_json, options, .. } => json_union(py, *exact_json, options, j)?,
        Kind::Model { .. } => json_model(py, &model_spec(node)?, j)?,
        Kind::ModelRef { cls, resolved } => {
            let validator = resolve_ref(py, cls, resolved)?;
            json_model(py, &model_spec(&validator.get().root)?, j)?
        }
        // Python converters work on Python objects; strict checks the same objects json.loads gives
        Kind::PyFunc { .. } | Kind::Strict { .. } => return validate_res(py, node, &json_to_py(py, j)?),
    };
    if let (NoRule, Some(fallback)) = (&r, &node.fallback) {
        return fallback.bind(py).call1((json_to_py(py, j)?,)).map(Value);
    }
    Ok(r)
}

#[inline(always)]
fn validate_json<'py>(py: Python<'py>, node: &Node, j: &JsonValue<'_>) -> PyResult<Bound<'py, PyAny>> {
    match validate_json_res(py, node, j)? {
        Value(x) => Ok(x),
        other => Err(conversion_error(py, &other, node, &json_to_py(py, j)?)),
    }
}

// ---------- schema building ----------

fn optional_obj(x: Bound<'_, PyAny>) -> Option<Py<PyAny>> {
    if x.is_none() { None } else { Some(x.unbind()) }
}

fn exact_json_mask(py: Python<'_>, exact: &[Py<PyAny>]) -> u8 {
    let mut mask = 0;
    for t in exact {
        let t = t.bind(py);
        if t.is(py.get_type::<PyString>()) {
            mask |= J_STR;
        } else if t.is(py.get_type::<PyBool>()) {
            mask |= J_BOOL;
        } else if t.is(py.get_type::<PyInt>()) {
            mask |= J_INT;
        } else if t.is(py.get_type::<PyFloat>()) {
            mask |= J_FLOAT;
        } else if t.is(py.None().into_bound(py).get_type()) {
            mask |= J_NULL;
        }
    }
    mask
}

fn build_nodes(specs: &Bound<'_, PyAny>) -> PyResult<Vec<Node>> {
    specs.cast::<PyTuple>()?.iter().map(|o| build_node(&o)).collect()
}

/// Every node is a tuple (kind, type_name, fallback, *args)
fn build_node(spec: &Bound<'_, PyAny>) -> PyResult<Node> {
    let py = spec.py();
    let t = spec.cast::<PyTuple>()?;
    let kind_id: u8 = t.get_item(0)?.extract()?;
    let tname = t.get_item(1)?.unbind();
    let fallback = optional_obj(t.get_item(2)?);
    let arg = |i: usize| t.get_item(3 + i);
    let kind = match kind_id {
        K_ANY => Kind::Any,
        K_STR => Kind::Str,
        K_INT => Kind::Int,
        K_FLOAT => Kind::Float,
        K_BOOL => Kind::Bool,
        K_NONE => Kind::NoneT,
        K_LIST => Kind::List(Box::new(build_node(&arg(0)?)?)),
        K_DICT => Kind::Dict(Box::new(build_node(&arg(0)?)?), Box::new(build_node(&arg(1)?)?)),
        K_UNION => {
            let options = build_nodes(&arg(0)?)?;
            let exact_obj = arg(1)?;
            let exact: Vec<Py<PyAny>> = exact_obj.cast::<PyTuple>()?.iter().map(|x| x.unbind()).collect();
            let exact_json = exact_json_mask(py, &exact);
            Kind::Union { exact, exact_json, options }
        }
        K_MODEL => {
            let cls = arg(0)?.cast_into::<PyType>()?.unbind();
            // Each field is (name, key, node, has_default, factory, info)
            let specs = arg(1)?;
            let specs = specs.cast::<PyTuple>()?;
            let mut fields = Vec::with_capacity(specs.len());
            let mut index = HashMap::new();
            for (i, f) in specs.iter().enumerate() {
                let f = f.cast::<PyTuple>()?;
                let name: String = f.get_item(0)?.extract()?;
                let rkey: String = f.get_item(1)?.extract()?;
                index.insert(rkey.clone(), i);
                fields.push(Field {
                    name: PyString::intern(py, &name).unbind(),
                    key: PyString::intern(py, &rkey).unbind(),
                    rkey,
                    node: build_node(&f.get_item(2)?)?,
                    has_default: f.get_item(3)?.is_truthy()?,
                    factory: optional_obj(f.get_item(4)?),
                    info: f.get_item(5)?.unbind(),
                });
            }
            Kind::Model {
                cls,
                fields,
                index,
                forbid_extra: arg(2)?.is_truthy()?,
                use_setattr: arg(3)?.is_truthy()?,
                custom_dump: arg(4)?.is_truthy()?,
            }
        }
        K_MODELREF => Kind::ModelRef { cls: arg(0)?.unbind(), resolved: PyOnceLock::new() },
        K_PYFUNC => Kind::PyFunc { cls: optional_obj(arg(0)?), func: arg(1)?.unbind() },
        // (items, variadic): one item node for tuple[X, ...], a node per position otherwise
        K_TUPLE => {
            let items = build_nodes(&arg(0)?)?;
            let variadic = arg(1)?.is_truthy()?;
            if variadic && items.len() != 1 {
                return Err(PyTypeError::new_err("a variadic tuple needs exactly one item node"));
            }
            Kind::Tuple { items, variadic }
        }
        // (item, frozen)
        K_SET => Kind::Set { item: Box::new(build_node(&arg(0)?)?), frozen: arg(1)?.is_truthy()? },
        // (cls, subclasses, items, variadic): items are () or (item,) for list, set, frozenset and
        // tuple[X, ...], (key, value) for dict, a node per position for a tuple with variadic false
        K_STRICT => {
            let cls = arg(0)?.cast_into::<PyType>()?;
            let items = build_nodes(&arg(2)?)?;
            let variadic = arg(3)?.is_truthy()?;
            let is = |t: Bound<'_, PyType>| cls.is(t);
            let (is_tuple, is_dict) = (is(py.get_type::<PyTuple>()), is(py.get_type::<PyDict>()));
            let each = is_tuple || is(py.get_type::<PyList>()) || is(py.get_type::<PySet>()) || is(py.get_type::<PyFrozenSet>());
            let items = if is_tuple && !variadic {
                StrictItems::Fixed(items)
            } else {
                let mut it = items.into_iter();
                match (it.next(), it.next(), it.next()) {
                    (None, _, _) => StrictItems::None,
                    (Some(item), None, _) if each => StrictItems::Each(Box::new(item)),
                    (Some(key), Some(value), None) if is_dict => StrictItems::Dict(Box::new(key), Box::new(value)),
                    _ => return Err(PyTypeError::new_err("strict items must match the container type")),
                }
            };
            Kind::Strict { cls: cls.unbind(), subclasses: arg(1)?.is_truthy()?, items }
        }
        _ => return Err(PyTypeError::new_err(format!("unknown node kind: {kind_id}"))),
    };
    Ok(Node { kind, tname, fallback })
}

// ---------- dump (model -> dict) ----------

fn dump_model<'py>(py: Python<'py>, m: &ModelSpec<'_>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for f in m.fields {
        let v = match obj.getattr(f.name.bind(py)) {
            Ok(v) => v,
            Err(e) if e.is_instance_of::<PyAttributeError>(py) => return Err(missing_error(py, &f.info)),
            Err(e) => return Err(e),
        };
        out.set_item(f.key.bind(py), dump_value(py, Some(&f.node), &v)?)?;
    }
    Ok(out)
}

/// Copies containers and turns models into dicts; `hint` is the node the value was validated with
fn dump_value<'py>(py: Python<'py>, hint: Option<&Node>, v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let x = v.as_ptr();
    let scalar = unsafe {
        ffi::PyUnicode_CheckExact(x) != 0
            || ffi::PyLong_CheckExact(x) != 0
            || ffi::PyFloat_CheckExact(x) != 0
            || ffi::PyBool_Check(x) != 0
            || x == ffi::Py_None()
    };
    if scalar {
        return Ok(v.clone());
    }
    let base = MODEL_BASE.get(py).ok_or_else(not_set_up)?;
    if is_instance_of(v, base) {
        return dump_nested(py, hint, v);
    }
    if let Ok(list) = v.cast::<PyList>() {
        let item = hint.and_then(|n| match &n.kind {
            Kind::List(item) => Some(&**item),
            Kind::Strict { items: StrictItems::Each(item), .. } => Some(&**item),
            _ => None,
        });
        let out = PyList::empty(py);
        for x in list.iter() {
            out.append(dump_value(py, item, &x)?)?;
        }
        return Ok(out.into_any());
    }
    if let Ok(dict) = v.cast::<PyDict>() {
        let item = hint.and_then(|n| match &n.kind {
            Kind::Dict(_, item) => Some(&**item),
            Kind::Strict { items: StrictItems::Dict(_, item), .. } => Some(&**item),
            _ => None,
        });
        let out = PyDict::new(py);
        let (mut pos, mut kp, mut vp): (ffi::Py_ssize_t, *mut ffi::PyObject, *mut ffi::PyObject) =
            (0, ptr::null_mut(), ptr::null_mut());
        while unsafe { ffi::PyDict_Next(dict.as_ptr(), &mut pos, &mut kp, &mut vp) } != 0 {
            // Strong references: a custom to_dict of a nested model may change the dict
            let (k, x) = unsafe { (Bound::from_borrowed_ptr(py, kp), Bound::from_borrowed_ptr(py, vp)) };
            out.set_item(k, dump_value(py, item, &x)?)?;
        }
        return Ok(out.into_any());
    }
    if let Ok(tuple) = v.cast::<PyTuple>() {
        // A node for each position: the same one for tuple[X, ...], none if the length differs
        let node_at = |i: usize| -> Option<&Node> {
            match &hint?.kind {
                Kind::Tuple { items, variadic: true } => items.first(),
                Kind::Tuple { items, variadic: false } if items.len() == tuple.len() => items.get(i),
                Kind::Strict { items: StrictItems::Each(item), .. } => Some(&**item),
                Kind::Strict { items: StrictItems::Fixed(nodes), .. } if nodes.len() == tuple.len() => nodes.get(i),
                _ => None,
            }
        };
        let mut out = Vec::with_capacity(tuple.len());
        for (i, x) in tuple.iter().enumerate() {
            out.push(dump_value(py, node_at(i), &x)?);
        }
        return Ok(PyTuple::new(py, out)?.into_any());
    }
    if v.cast::<PySet>().is_ok() || v.cast::<PyFrozenSet>().is_ok() {
        let item = hint.and_then(|n| match &n.kind {
            Kind::Set { item, .. } => Some(&**item),
            Kind::Strict { items: StrictItems::Each(item), .. } => Some(&**item),
            _ => None,
        });
        let out = PyList::empty(py);
        for x in v.try_iter()? {
            out.append(dump_value(py, item, &x?)?)?;
        }
        // Built by the value's own type, like type(value)(...) in pydantist
        return v.get_type().call1((out,));
    }
    Ok(v.clone())
}

fn dump_nested<'py>(py: Python<'py>, hint: Option<&Node>, v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let tp = v.get_type();
    // The field's own model type when it matches exactly; subclasses and Any fields ask the resolver
    let hinted = match hint.map(|n| &n.kind) {
        Some(Kind::ModelRef { cls, resolved }) if cls.as_ptr() == tp.as_ptr() => Some(resolve_ref(py, cls, resolved)?),
        _ => None,
    };
    let looked_up;
    let validator = match hinted {
        Some(h) => h,
        None => {
            let resolver = RESOLVER.get(py).ok_or_else(not_set_up)?;
            looked_up = resolver.call1(py, (tp,))?.extract::<Py<Validator>>(py)?;
            &looked_up
        }
    };
    let m = model_spec(&validator.get().root)?;
    if m.custom_dump {
        return v.call_method0(intern!(py, "to_dict"));
    }
    dump_model(py, &m, v).map(Bound::into_any)
}

// ---------- Python API ----------

/// Compiled validator for one schema
#[pyclass(frozen, module = "rustdantist._core")]
struct Validator {
    root: Node,
}

#[pymethods]
impl Validator {
    /// Validates and converts `data` according to the schema; a model schema takes only a dict
    fn validate<'py>(&self, py: Python<'py>, data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if let Kind::Model { .. } = self.root.kind {
            // Unlike a model field, from_dict() accepts neither an instance nor JSON text
            let r = match data.cast::<PyDict>() {
                Ok(d) => dict_model(py, &model_spec(&self.root)?, d)?,
                Err(_) => NoRule,
            };
            return match r {
                Value(x) => Ok(x),
                other => Err(conversion_error(py, &other, &self.root, data)),
            };
        }
        validate(py, &self.root, data)
    }

    /// Parses JSON (str or bytes) and validates it in one step, without building Python dicts first
    fn validate_json<'py>(&self, py: Python<'py>, data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let bytes: &[u8] = if let Ok(b) = data.cast::<PyBytes>() {
            b.as_bytes()
        } else if let Ok(s) = data.cast::<PyString>() {
            s.to_str()?.as_bytes()
        } else {
            return Err(PyTypeError::new_err("validate_json() expects str or bytes"));
        };
        // allow_inf_nan matches json.loads, which accepts NaN and Infinity
        let parsed = JsonValue::parse(bytes, true)
            .map_err(|e| PyValueError::new_err(format!("Invalid JSON: {}", e.description(bytes))))?;
        if let (Kind::Model { .. }, false) = (&self.root.kind, matches!(parsed, JsonValue::Object(_))) {
            // A model needs a JSON object, not a JSON string with an object inside
            return Err(conversion_error(py, &NoRule, &self.root, &json_to_py(py, &parsed)?));
        }
        validate_json(py, &self.root, &parsed)
    }

    /// Model instance -> dict with field keys (aliases), like pydantist's to_dict
    fn dump<'py>(&self, py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        dump_model(py, &model_spec(&self.root)?, obj)
    }
}

/// Builds a Validator from a schema spec
#[pyfunction]
fn build(spec: &Bound<'_, PyAny>) -> PyResult<Validator> {
    Ok(Validator { root: build_node(spec)? })
}

/// Configures error factories and callbacks; must be called once before validation
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn setup(
    py: Python<'_>,
    unparseable: Py<PyAny>,
    invalid: Py<PyAny>,
    strict: Py<PyAny>,
    missing: Py<PyAny>,
    extra: Py<PyAny>,
    loads: Py<PyAny>,
    resolver: Py<PyAny>,
    model_base: Py<PyType>,
) -> PyResult<()> {
    let already = UNPARSEABLE.set(py, unparseable).is_err()
        | INVALID.set(py, invalid).is_err()
        | STRICT.set(py, strict).is_err()
        | MISSING_FIELD.set(py, missing).is_err()
        | EXTRA_FIELDS.set(py, extra).is_err()
        | JSON_LOADS.set(py, loads).is_err()
        | RESOLVER.set(py, resolver).is_err()
        | MODEL_BASE.set(py, model_base).is_err();
    if already {
        return Err(PyTypeError::new_err("rustdantist.setup() can only be called once"));
    }
    Ok(())
}

#[pymodule(gil_used = true)]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SCHEMA_VERSION", SCHEMA_VERSION)?;
    for (name, value) in [
        ("K_ANY", K_ANY),
        ("K_STR", K_STR),
        ("K_INT", K_INT),
        ("K_FLOAT", K_FLOAT),
        ("K_BOOL", K_BOOL),
        ("K_LIST", K_LIST),
        ("K_DICT", K_DICT),
        ("K_UNION", K_UNION),
        ("K_MODEL", K_MODEL),
        ("K_PYFUNC", K_PYFUNC),
        ("K_NONE", K_NONE),
        ("K_MODELREF", K_MODELREF),
        ("K_STRICT", K_STRICT),
        ("K_TUPLE", K_TUPLE),
        ("K_SET", K_SET),
    ] {
        m.add(name, value)?;
    }
    m.add_class::<Validator>()?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(setup, m)?)?;
    Ok(())
}
