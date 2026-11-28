use std::ptr;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};

/// Bump on any incompatible change of the spec format or of `setup()`
const SCHEMA_VERSION: u32 = 2;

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

/// unparseable(value, type_name): no conversion rule for the value's type
static UNPARSEABLE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// invalid(value, type_name): a rule exists, but the value is not acceptable
static INVALID: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// missing(field_name): a required field is absent
static MISSING_FIELD: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static JSON_LOADS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static RESOLVER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

struct Node {
    kind: Kind,
    tname: Py<PyAny>,
}

struct Field {
    name: Py<PyString>,
    node: Node,
    has_default: bool,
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
    Union { exact: Vec<Py<PyAny>>, options: Vec<Node> },
    Model { cls: Py<PyType>, fields: Vec<Field>, use_setattr: bool },
    ModelRef { cls: Py<PyAny>, resolved: PyOnceLock<Py<Validator>> },
    PyFunc { cls: Option<Py<PyAny>>, func: Py<PyAny> },
}

/// Outcome of a conversion attempt
enum Res<'py> {
    Value(Bound<'py, PyAny>),
    /// No conversion rule for the value's type
    NoRule,
    /// A rule exists, but the value is not acceptable
    Invalid,
}

use Res::{Invalid, NoRule, Value};

type Conv<'py> = PyResult<Res<'py>>;

fn not_set_up() -> PyErr {
    PyTypeError::new_err("rustdantist.setup() must be called before validation")
}

// ---------- errors ----------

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

fn conversion_error<'py>(py: Python<'py>, res: &Res<'py>, node: &Node, value: &Bound<'py, PyAny>) -> PyErr {
    let factory = if matches!(res, NoRule) { &UNPARSEABLE } else { &INVALID };
    raise_from(py, factory, PyTuple::new(py, [value.clone(), node.tname.bind(py).clone()]))
}

/// Prepends a location (field name or index) to the error's `path` tuple, if it has one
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

// ---------- string parsing ----------

fn strip(s: &str) -> &str {
    s.trim_matches(|c| c == ' ' || c == '\t' || c == '\n' || c == '\r')
}

fn str_to_int<'py>(py: Python<'py>, s: &Bound<'py, PyString>) -> Conv<'py> {
    let text = strip(s.to_str()?);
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

fn str_to_float<'py>(py: Python<'py>, s: &Bound<'py, PyString>) -> Conv<'py> {
    match strip(s.to_str()?).parse::<f64>() {
        Ok(d) => Ok(Value(PyFloat::new(py, d).into_any())),
        Err(_) => Ok(Invalid),
    }
}

const TRUE_WORDS: [&str; 7] = ["true", "t", "yes", "y", "on", "+", "1"];
const FALSE_WORDS: [&str; 7] = ["false", "f", "no", "n", "off", "-", "0"];

fn py_bool(py: Python<'_>, b: bool) -> Res<'_> {
    Value(PyBool::new(py, b).to_owned().into_any())
}

fn str_to_bool<'py>(py: Python<'py>, s: &Bound<'py, PyString>) -> Conv<'py> {
    let text = strip(s.to_str()?);
    if TRUE_WORDS.iter().any(|w| text.eq_ignore_ascii_case(w)) {
        return Ok(py_bool(py, true));
    }
    if FALSE_WORDS.iter().any(|w| text.eq_ignore_ascii_case(w)) {
        return Ok(py_bool(py, false));
    }
    Ok(Invalid)
}

// ---------- scalar conversions ----------

fn conv_str<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> Conv<'py> {
    if let Ok(b) = v.cast_exact::<PyBool>() {
        let s = if b.is_true() { intern!(py, "true") } else { intern!(py, "false") };
        return Ok(Value(s.clone().into_any()));
    }
    if v.is_exact_instance_of::<PyInt>() || v.is_exact_instance_of::<PyFloat>() {
        return Ok(Value(v.str()?.into_any()));
    }
    Ok(NoRule)
}

fn conv_int<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> Conv<'py> {
    if let Ok(b) = v.cast_exact::<PyBool>() {
        return Ok(Value((b.is_true() as i64).into_pyobject(py)?.into_any()));
    }
    if let Ok(f) = v.cast_exact::<PyFloat>() {
        let d = f.value();
        if !d.is_finite() || d != d.floor() {
            return Ok(Invalid);
        }
        return unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyLong_FromDouble(d)) }.map(Value);
    }
    if let Ok(s) = v.cast_exact::<PyString>() {
        return str_to_int(py, s);
    }
    Ok(NoRule)
}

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
        return str_to_float(py, s);
    }
    Ok(NoRule)
}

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
        return str_to_bool(py, s);
    }
    Ok(NoRule)
}

// ---------- containers ----------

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
    unsafe {
        let out_ptr = ffi::PyList_New(n as ffi::Py_ssize_t);
        // Owns the new list; slots not yet filled are NULL, which list dealloc tolerates
        let out = Bound::from_owned_ptr_or_err(py, out_ptr)?;
        for i in 0..n {
            let x = list.get_item_unchecked(i);
            match validate(py, item, &x) {
                Ok(y) => ffi::PyList_SET_ITEM(out_ptr, i as ffi::Py_ssize_t, y.into_ptr()),
                Err(e) => {
                    let idx = i.into_pyobject(py)?;
                    return Err(add_path(py, e, idx.as_any()));
                }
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
    for (k, x) in dict.iter() {
        let nk = validate(py, key, &k).map_err(|e| add_path(py, e, &k))?;
        let nx = validate(py, item, &x).map_err(|e| add_path(py, e, &k))?;
        out.set_item(nk, nx)?;
    }
    // Two keys collapsed into one after conversion, e.g. "1" and "01" -> 1
    if out.len() != dict.len() {
        return Ok(Invalid);
    }
    Ok(Value(out.into_any()))
}

fn conv_union<'py>(py: Python<'py>, exact: &[Py<PyAny>], options: &[Node], v: &Bound<'py, PyAny>) -> Conv<'py> {
    // Exact type first, so "5" stays a str for int | str
    let tp = v.get_type().as_ptr();
    if exact.iter().any(|t| t.as_ptr() == tp) {
        return Ok(Value(v.clone()));
    }
    for opt in options {
        match validate(py, opt, v) {
            Ok(r) => return Ok(Value(r)),
            Err(e) if e.is_instance_of::<PyValueError>(py) => continue,
            Err(e) => return Err(e),
        }
    }
    // Same as pure-Python pydantist: no option accepted the value
    Ok(NoRule)
}

fn conv_model<'py>(
    py: Python<'py>,
    cls: &Py<PyType>,
    fields: &[Field],
    use_setattr: bool,
    v: &Bound<'py, PyAny>,
) -> Conv<'py> {
    if v.is_instance(cls.bind(py))? {
        return Ok(Value(v.clone()));
    }
    let data = match v.cast::<PyDict>() {
        Ok(d) => d,
        Err(_) => return Ok(NoRule),
    };

    // Create the instance without calling __init__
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

    for f in fields {
        let name = f.name.bind(py);
        let x = match data.get_item(name)? {
            Some(x) => x,
            None if f.has_default => continue,
            None => return Err(raise_from(py, &MISSING_FIELD, PyTuple::new(py, [name]))),
        };
        let y = validate(py, &f.node, &x).map_err(|e| add_path(py, e, name.as_any()))?;
        match &values {
            Some(d) => d.set_item(name, y)?,
            None => obj.setattr(name, y)?,
        }
    }
    Ok(Value(obj))
}

// ---------- dispatcher ----------

fn validate<'py>(py: Python<'py>, node: &Node, v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let r = match &node.kind {
        Kind::Any => return Ok(v.clone()),
        Kind::Str => {
            if v.is_exact_instance_of::<PyString>() {
                return Ok(v.clone());
            }
            conv_str(py, v)?
        }
        Kind::Int => {
            if v.is_exact_instance_of::<PyInt>() {
                return Ok(v.clone());
            }
            conv_int(py, v)?
        }
        Kind::Float => {
            if v.is_exact_instance_of::<PyFloat>() {
                return Ok(v.clone());
            }
            conv_float(py, v)?
        }
        Kind::Bool => {
            if v.is_exact_instance_of::<PyBool>() {
                return Ok(v.clone());
            }
            conv_bool(py, v)?
        }
        Kind::NoneT => {
            if v.is_none() {
                return Ok(v.clone());
            }
            NoRule
        }
        Kind::List(item) => conv_list(py, item, v)?,
        Kind::Dict(key, item) => conv_dict(py, key, item, v)?,
        Kind::Union { exact, options } => conv_union(py, exact, options, v)?,
        Kind::Model { cls, fields, use_setattr } => conv_model(py, cls, fields, *use_setattr, v)?,
        Kind::ModelRef { cls, resolved } => {
            // Resolved lazily, so models may reference themselves or be declared later
            let validator = resolved.get_or_try_init(py, || -> PyResult<Py<Validator>> {
                RESOLVER.get(py).ok_or_else(not_set_up)?.call1(py, (cls,))?.extract(py).map_err(Into::into)
            })?;
            return validate(py, &validator.get().root, v);
        }
        Kind::PyFunc { cls, func } => {
            if let Some(c) = cls {
                if v.get_type().as_ptr() == c.as_ptr() {
                    return Ok(v.clone());
                }
            }
            return func.bind(py).call1((v,));
        }
    };
    match r {
        Value(x) => Ok(x),
        other => Err(conversion_error(py, &other, node, v)),
    }
}

// ---------- schema building ----------

fn build_node(spec: &Bound<'_, PyAny>) -> PyResult<Node> {
    let py = spec.py();
    let t = spec.cast::<PyTuple>()?;
    let kind_id: u8 = t.get_item(0)?.extract()?;
    let tname = t.get_item(1)?.unbind();
    let kind = match kind_id {
        K_ANY => Kind::Any,
        K_STR => Kind::Str,
        K_INT => Kind::Int,
        K_FLOAT => Kind::Float,
        K_BOOL => Kind::Bool,
        K_NONE => Kind::NoneT,
        K_LIST => Kind::List(Box::new(build_node(&t.get_item(2)?)?)),
        K_DICT => Kind::Dict(Box::new(build_node(&t.get_item(2)?)?), Box::new(build_node(&t.get_item(3)?)?)),
        K_UNION => {
            let opts = t.get_item(2)?;
            let options = opts.cast::<PyTuple>()?.iter().map(|o| build_node(&o)).collect::<PyResult<Vec<_>>>()?;
            let exact_obj = t.get_item(3)?;
            let exact = exact_obj.cast::<PyTuple>()?.iter().map(|x| x.unbind()).collect();
            Kind::Union { exact, options }
        }
        K_MODEL => {
            let cls = t.get_item(2)?.cast_into::<PyType>()?.unbind();
            let names = t.get_item(3)?;
            let specs = t.get_item(4)?;
            let defaults = t.get_item(5)?;
            let (names, specs, defaults) =
                (names.cast::<PyTuple>()?, specs.cast::<PyTuple>()?, defaults.cast::<PyTuple>()?);
            let mut fields = Vec::with_capacity(names.len());
            for i in 0..names.len() {
                let name: String = names.get_item(i)?.extract()?;
                fields.push(Field {
                    name: PyString::intern(py, &name).unbind(),
                    node: build_node(&specs.get_item(i)?)?,
                    has_default: defaults.get_item(i)?.is_truthy()?,
                });
            }
            Kind::Model { cls, fields, use_setattr: t.get_item(6)?.is_truthy()? }
        }
        K_MODELREF => Kind::ModelRef { cls: t.get_item(2)?.unbind(), resolved: PyOnceLock::new() },
        K_PYFUNC => {
            let c = t.get_item(2)?;
            Kind::PyFunc { cls: if c.is_none() { None } else { Some(c.unbind()) }, func: t.get_item(3)?.unbind() }
        }
        _ => return Err(PyTypeError::new_err(format!("unknown node kind: {kind_id}"))),
    };
    Ok(Node { kind, tname })
}

// ---------- Python API ----------

/// Compiled validator for one schema
#[pyclass(frozen, module = "rustdantist._core")]
struct Validator {
    root: Node,
}

#[pymethods]
impl Validator {
    /// Validates and converts `data` according to the schema
    fn validate<'py>(&self, py: Python<'py>, data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        validate(py, &self.root, data)
    }
}

/// Builds a Validator from a schema spec
#[pyfunction]
fn build(spec: &Bound<'_, PyAny>) -> PyResult<Validator> {
    Ok(Validator { root: build_node(spec)? })
}

/// Configures error factories and callbacks; must be called once before validation
#[pyfunction]
fn setup(
    py: Python<'_>,
    unparseable: Py<PyAny>,
    invalid: Py<PyAny>,
    missing: Py<PyAny>,
    loads: Py<PyAny>,
    resolver: Py<PyAny>,
) -> PyResult<()> {
    let already = UNPARSEABLE.set(py, unparseable).is_err()
        | INVALID.set(py, invalid).is_err()
        | MISSING_FIELD.set(py, missing).is_err()
        | JSON_LOADS.set(py, loads).is_err()
        | RESOLVER.set(py, resolver).is_err();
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
    ] {
        m.add(name, value)?;
    }
    m.add_class::<Validator>()?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(setup, m)?)?;
    Ok(())
}
