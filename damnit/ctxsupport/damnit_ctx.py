"""Core DAMNIT context types and helpers.

This module is made available by manipulating sys.path

We aim to maintain compatibility with older Python 3 versions (currently 3.9+)
than the DAMNIT code in general, to allow running context files in other Python
environments.
"""
import contextvars
import hashlib
import inspect
import logging
import re
import sys
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import  InitVar, dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import NoneType
from typing import Any

import h5py
import numpy as np
import xarray as xr
from damnit_exceptions import GroupError, Skip

__all__ = [
    "Cell",
    "Group",
    "GroupError",
    "Pipeline",
    "RunData",
    "Skip",
    "Variable"
]

log = logging.getLogger(__name__)


THUMBNAIL_SIZE = 300 # px


_DEFAULT_PIPELINE_STATE = contextvars.ContextVar(
    "damnit_ctx_default_pipeline", default=None
)


@dataclass
class _PipelineState:
    pipeline: "Pipeline"
    explicit: bool = False
    used: bool = False


def isinstance_no_import(obj, mod: str, cls: str):
    """Check if isinstance(obj, mod.cls) without loading mod"""
    m = sys.modules.get(mod)
    if m is None:
        return False

    return isinstance(obj, getattr(m, cls))


class RunData(Enum):
    RAW = "raw"
    PROC = "proc"
    ALL = "all"


class Variable:
    _name = None

    def __init__(
            self, title=None, description=None, summary=None, data=None,
            cluster=False, tags=None, transient=False, units=None
    ):
        self.tags = (tags,) if isinstance(tags, str) else tags
        self.description = description
        self.summary = summary
        self.cluster = cluster
        self.transient = transient
        self.units = units
        self._data = data
        self._annotation_overrides = None

        if callable(title):
            # @Variable called without parenthesis
            func = title
            self.title = None
            self(func)
        else:
            self.title = title

    # @Variable() is used as a decorator on a function that computes a value
    def __call__(self, func):
        self.func = func
        self.name = func.__name__
        if self.title is None:
            self.title = self.name
        if self.description is None:
            self.description = inspect.getdoc(func)
        return self

    def __get__(self, instance, owner):
        if is_group_instance(instance):
            # Return a proxy that resolves the group name lazily after context exec.
            return GroupBoundVariable(instance, self)
        return self

    def check(self):
        problems = []
        if not all(part.isidentifier() for part in self.name.split(".")):
            problems.append(
                f"The variable name {self.name!r} is not a valid Python identifier or dotted name"
            )
        if self._data not in (None, "raw", "proc"):
            problems.append(
                f"data={self._data!r} for variable {self.name} (can be 'raw'/'proc')"
            )
        if self.tags is not None:
            if not isinstance(self.tags, Iterable) or not all(
                isinstance(tag, str) and tag != "" for tag in self.tags
            ):
                problems.append(
                    f"tags={self.tags!r} for variable {self.name} "
                    "(must be a non-empty string or an iterable of strings)"
                )
        if self.units is not None:
            if not isinstance(self.units, str) or self.units == "":
                problems.append(
                    f"units={self.units!r} for variable {self.name} "
                    "(must be a non-empty string)"
                )

        return problems

    @property
    def data(self):
        """
        Return the RunData of the Variable.
        """
        return RunData.RAW if self._data is None else RunData(self._data)

    def arg_dependencies(self, prefix="var#"):
        """
        Get all direct dependencies of this Variable with a certain
        type/prefix. Returns a dict of argument name to variable name.
        """
        return { arg_name: annotation.removeprefix(prefix)
                 for arg_name, annotation in self.annotations().items()
                 if annotation.startswith(prefix) }

    def annotations(self):
        """
        Get all annotated arguments of this Variable (including meta arguments,
        unlike `Variable.dependencies()`).

        Returns a dict of argument names to their annotations.
        """
        if self._annotation_overrides is not None:
            return self._annotation_overrides
        return getattr(self.func, '__annotations__', {})

    def evaluate(self, run_data, kwargs):
        cell = self.func(run_data, **kwargs)

        if self.transient:
            if not isinstance(cell, Cell):
                cell = _DummyCell(cell)
        else:
            if not isinstance(cell, Cell):
                cell = Cell(cell)

            if cell.summary is None:
                cell.summary = self.summary
            if cell.units is None:
                cell.units = self.units
        return cell


class _DummyCell:
    """For transient results, holds data with no type checks"""
    def __init__(self, data):
        self.data = data


class Cell:
    """A container for data with customizable table display options.

    Validates and converts input data to HDF5-compatible formats.
    Provides flexible summary generation through direct values or numpy functions.
    Supports visual customization with bold text and background colors.

    Parameters
    ----------
    data : array-like, Figure, Dataset, str, or None
        The main data to store
    summary : str, optional
        Name of numpy function to compute summary from data
    summary_value : str or number, optional
        Direct value to use as summary
    bold : bool, optional
        Whether to display cell in bold
    background : str or sequence, optional
        Cell background color as hex string ('#ffcc00') or RGB sequence (0-255)
    units : str, optional
        Physical units associated with the saved data and summary.
    preview : array or figure object, optional
        A plot, 1D or 2D array to show when double-clicking the table cell.
    """
    def __init__(self, data, summary=None, summary_value=None, bold=None, background=None,
                 *, preview=None, units=None):
        # If the user returns an Axes, save the whole Figure
        if isinstance_no_import(data, 'matplotlib.axes', 'Axes'):
            data = data.get_figure()

        isfig = isinstance_no_import(data, 'matplotlib.figure', 'Figure') or \
                isinstance_no_import(data, 'plotly.graph_objs', 'Figure')
        ispandas = isinstance_no_import(data, 'pandas', 'Series') or \
                   isinstance_no_import(data, 'pandas', 'DataFrame')

        if not (isfig or ispandas or isinstance(data, (xr.Dataset, xr.DataArray, str, type(None)))):
            data = np.asarray(data)
            # Numpy will wrap any Python object, but only native arrays
            # can be saved in HDF5, not those containing Python objects.
            if data.dtype.hasobject:
                raise TypeError(f"Returned data type {type(data)} cannot be saved")
            elif not np.issubdtype(data.dtype, np.number):
                try:
                    h5py.h5t.py_create(data.dtype, logical=True)
                except TypeError:
                    raise TypeError(
                        f"Returned data type {type(data)} whose native "
                        f"array type {data.dtype} cannot be saved",
                    )

        if summary_value is not None and not isinstance(summary_value, str):
            arr = np.asarray(summary_value)
            if arr.dtype.hasobject:
                raise TypeError(f"summary_value should be number or string, not {type(summary)}")
            elif not np.issubdtype(arr.dtype, np.number):
                try:
                    h5py.h5t.py_create(arr.dtype, logical=True)
                except TypeError:
                    raise TypeError(
                        f"Summary value {type(arr)} whose native "
                        f"array type {arr.dtype} cannot be saved",
                    )
            summary_value = arr

        if preview is not None:
            if isinstance(preview, (np.ndarray, xr.DataArray)):
                if preview.ndim not in (1, 2):
                    raise TypeError(
                        f"preview should be a 1D or 2D array (shape is {preview.shape})"
                    )
                elif not (np.issubdtype(preview.dtype, np.number) or preview.dtype == bool):
                    raise TypeError("preview array should be numeric")
            elif isinstance_no_import(preview, 'matplotlib.axes', 'Axes'):
                preview = preview.get_figure()
            elif not (
                    isinstance_no_import(preview, 'matplotlib.figure', 'Figure') or
                    isinstance_no_import(preview, 'plotly.graph_objs', 'Figure')
            ):
                raise TypeError("preview must be an array or a figure object "
                                f"(got {type(preview)})")

        if units is None and isinstance(data, xr.DataArray):
            da_units = data.attrs.get("units")
            if isinstance(da_units, str):
                units = da_units
        if not isinstance(units, (str, NoneType)):
            raise TypeError(f"units should be a string, not {type(units)}")

        self.data = data
        self.summary = summary
        self.summary_value = summary_value
        self.bold = bold
        self.background = self._normalize_colour(background)
        self.units = units
        self.preview = preview

    @staticmethod
    def _normalize_colour(c):
        if isinstance(c, str):
            if not re.match(r'#[0-9A-Fa-f]{6}', c):
                raise ValueError("Colour string should be hex code (like '#ffcc00')")
            b = bytes.fromhex(c[1:])
            return np.frombuffer(b, dtype=np.uint8)
        elif isinstance(c, Sequence):
            if not len(c) == 3:
                raise TypeError(f"Wrong number of values ({len(c)}) for R,G,B")
            if not all(0 <= v <= 255 for v in c):
                raise ValueError("Colour values must be 0 - 255")
            return np.array(c, dtype=np.uint8)
        elif c is None:
            return c
        else:
            raise TypeError(f"Don't understand colour as {type(c)}")

    def get_summary(self, log_name="unknown"):
        if self.summary_value is not None:
            return self.summary_value
        elif (self.data is not None) and (self.summary is not None):
            try:
                return np.asarray(getattr(np, self.summary)(self.data))
            except Exception:
                log.error("Failed to produce summary data for %s", log_name, exc_info=True)

        # If a summary wasn't specified, try some default fallbacks
        from damnit_writing import (
            downsample_line, figure2png, generate_thumbnail, line_thumbnail,
            plotly2png
        )
        data = self.preview if (self.preview is not None) else self.data
        if isinstance_no_import(data, 'pandas', 'Series'):
            data = data.to_numpy()

        if isinstance(data, str):
            return data
        elif isinstance(data, xr.Dataset):
            size = data.nbytes / 1e6
            return f"Dataset ({size:.2f}MB)"
        elif isinstance_no_import(data, 'pandas', 'DataFrame'):
            size = data.memory_usage(index=True, deep=True).sum() / 1e6
            return f"DataFrame ({size:.2f}MB)"
        elif isinstance_no_import(data, 'matplotlib.figure', 'Figure'):
            # For the sake of space and memory we downsample images to a
            # resolution of THUMBNAIL_SIZE pixels on the larger dimension.
            image_shape = data.get_size_inches() * data.dpi
            zoom_ratio = min(1, THUMBNAIL_SIZE / max(image_shape))
            try:
                return figure2png(data, dpi=(data.dpi * zoom_ratio))
            except Exception:
                logging.error("Error generating thumbnail for %s", log_name, exc_info=True)
                return "<thumbnail error>"
        elif isinstance_no_import(data, 'plotly.graph_objs', 'Figure'):
            return plotly2png(data)

        elif isinstance(data, (np.ndarray, xr.DataArray)):
            if data.ndim == 0:
                return data
            elif data.ndim == 1:
                try:
                    return downsample_line(data)
                except ModuleNotFoundError:
                    logging.warning(
                        'Downsampling library not found for trendline generation'
                        ', falling back to thumbnail generation for %s', log_name
                    )
                    try:
                        # fall back to generating thumbnail
                        return line_thumbnail(data)
                    except Exception:
                        logging.error(
                            "Error generating thumbnail for %s", log_name, exc_info=True)
                        return "<thumbnail error>"
                except Exception:
                    logging.error(
                        "Error generating trendline for %s", log_name, exc_info=True)
                    return "<trendline error>"
            elif data.ndim == 2:
                if isinstance(data, np.ndarray):
                    data = np.nan_to_num(data)
                else:
                    data = data.fillna(0)

                try:
                    return generate_thumbnail(data)
                except Exception:
                    logging.error("Error generating thumbnail for %s", log_name, exc_info=True)
                    return "<thumbnail error>"
            else:
                # Describe the full data (cell.data), not the preview data
                return f"{self.data.dtype}: {self.data.shape}"

        return None

    def _max_diff(self):
        a = self.data
        if isinstance_no_import(a, 'pandas', 'Series'):
            a = a.to_numpy()
        if isinstance(a, (np.ndarray, xr.DataArray)) and a.size > 1 and np.issubdtype(a.dtype, np.number):
            if np.issubdtype(a.dtype, np.bool_):
                return 1. if (True in a) and (False in a) else 0.
            return np.abs(np.subtract(np.nanmax(a), np.nanmin(a)), dtype=np.float64)

    def summary_attrs(self):
        d = {}
        if self.summary is not None:
            d['summary_method'] = self.summary
        if self.bold is not None:
            d['bold'] = self.bold
        if self.background is not None:
            d['background'] = self.background
        if self.units is not None:
            d['units'] = self.units
        if (max_diff := self._max_diff()) is not None:
            d['max_diff'] = max_diff
        return d


def _normalize_tags(tags) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, str):
        return (tags,)
    return tuple(tags)


def _inherit_group_config(cls):
    for base in cls.mro()[1:]:
        config = base.__dict__.get("__damnit_group_config__")
        if config is not None:
            return config
    return {}


def Group(
    _cls=None,
    *,
    tags: Iterable[str] | str | None = None,
):
    """Decorate a class to define a reusable group of Variables.

    Group instances are dataclasses, therefore a Group subclass must also be
    decorated with @Group. Instantiate them in the context file and access group
    variables as "<group>.<var>" names. Use "self#..." in Variable annotations
    to link to other group values or nested groups.

    A group has 4 default parameters, they must be set at instantiation (except
    for `tags`):
        name: str | None = None
            The group `name`. If None, the Group instance name assigned in the
            context file will be used.
        title: str | None = None
            The group `title`. If None, the group `name` will be used as title.
        tags: Iterable[str] | str | None = None
            Tags to merge into each variable's tags.
        sep: str = "/"
            The separator between group title and variable title when generating
            variable titles.

    A Group decorator can define the default value of the Group instance `tags`.
    `Tags` will be inherited from parent Group classes unless explicitly
    overridden.
    """
    RESERVED_GROUP_FIELDS = {
        "name": None,
        "title": None,
        "tags": None,
        "sep": "/",
    }

    def wrap(cls):
        # Prevent Group classes from shadowing internal config fields.
        reserved_fields = set(RESERVED_GROUP_FIELDS)
        defined_fields = set(getattr(cls, "__annotations__", {}))
        conflicts = sorted(reserved_fields & defined_fields)
        if conflicts:
            raise GroupError(
                "Group classes cannot define reserved fields: "
                f"{', '.join(conflicts)}"
            )
        explicit_attrs = reserved_fields & set(cls.__dict__)
        if explicit_attrs:
            conflicts = ", ".join(sorted(explicit_attrs))
            raise GroupError(
                "Group classes cannot override reserved attributes: "
                f"{conflicts}"
            )

        # inherit parents' Group tags if not redefined
        parent_config = _inherit_group_config(cls)
        nonlocal tags
        if tags is None:
            tags = parent_config.get("tags")
        tags = _normalize_tags(tags)

        cls.__damnit_group__ = True
        cls.__damnit_group_config__ = RESERVED_GROUP_FIELDS.copy()
        cls.__damnit_group_config__["tags"] = tags

        group_params = {
            name: o for (name, o) in cls.__dict__.items() if isinstance(o, Parameter)
        }
        param_names = tuple(group_params)

        annotations = dict(getattr(cls, "__annotations__", {}))
        annotations.update({
            "name": str | None,
            "title": str | None,
            "tags": Iterable[str] | str | None,
            "sep": str,
        } | {
            # Define InitVars for parameters, to allow them to be overridden
            # at group instantiation.
            name: InitVar[type(p.default)]
            for name, p in group_params.items()
        })
        cls.__annotations__ = annotations

        cls.name = field(default=RESERVED_GROUP_FIELDS["name"], kw_only=True)
        cls.title = field(default=RESERVED_GROUP_FIELDS["title"], kw_only=True)
        cls.sep = field(default=RESERVED_GROUP_FIELDS["sep"], kw_only=True)
        cls.tags = field(default=tags, kw_only=True)

        original_post_init = getattr(cls, "__post_init__", None)

        def __post_init__(self, *param_args):
            self.tags = _normalize_tags(self.tags)
            if self.title is None:
                self.title = self.name

            # dataclass InitVars are passed in positionally, in the same order
            # that they were defined.
            for name, val in zip(param_names, param_args):
                if isinstance(val, Parameter):
                    continue  # dataclass passed the class attribute in as a default
                param = getattr(self, name)
                setattr(self, name, replace(param, default=val))

            if original_post_init is not None:
                original_post_init(self)

        cls.__post_init__ = __post_init__

        return dataclass(cls, kw_only=True)

    if _cls is None:
        return wrap
    return wrap(_cls)


def is_group_instance(obj):
    """Return True if obj is an instance of a Group class."""
    return hasattr(type(obj), "__damnit_group__")


class GroupBoundVariable:
    """Proxy for accessing a Group `Variable` on an instance.

    1. It allows you to wire dependencies before the group’s final name is
       known, (because that name can be inferred from the global assignment
       after the context code runs) so we don't have to mutate or reuse the
       shared class-level Variable definition across instances by deferring the
       per-instance binding work until expand_groups().
    2. Prevents accidentally collecting this reference in case it leaks into the
       context top level namespace, which would cause duplicate variable
       definitions.

    The proxy forwards all other attribute access to the original `Variable`, so
    it behaves like a `Variable` for e.g. dependency wiring.
    """
    __damnit_group_bound__ = True

    def __init__(self, group, var_def):
        self._group = group
        self._var_def = var_def

    @property
    def name(self):
        return f"{self._group.name}.{self._var_def.name}"

    def __getattr__(self, attr):
        return getattr(self._var_def, attr)


class Pipeline:
    """Select and execute a set of Variables/Groups with a shared context.

    A Pipeline collects Variables and Group instances, compiles them into a
    ContextFile, and executes them with a run source. The run source can be
    provided directly via ``data=...`` or opened from ``proposal`` and
    ``run_number`` using ``extra_data.open_run``.
    """

    def __init__(
            self,
            proposal: int | None = None,
            run_number: int | None = None,
            *,
            name: str | None = None,
            data: Any | None = None,
            run_data: RunData | None = None,
            param_values: dict[str, Any] | None = None,
            _context: "ContextFile" = None,
    ):
        """Initialize a Pipeline.

        Args:
            name: name used for tracking pipelines.
            proposal: Proposal number for meta access or run opening.
            run_number: Run number for meta access or run opening.
            data: Object passed to Variable functions.
            param_values: dict for param# dependencies.
            _context: Precompiled context (e.g. from Pipeline.from_str() or select()).
        """
        self._name = name
        self.proposal = proposal
        self.run_number = run_number
        self.data = data
        self.run_data = self._normalize_run_data(run_data)
        self.param_values = dict(param_values or {})
        # Compiled ContextFile for this pipeline.
        self._context = _context
        # Results from the last execute() call, if any.
        self._last_results = None

    @classmethod
    def _new_state(cls):
        return _PipelineState(pipeline=cls(name="default"))

    @classmethod
    def default(cls):
        """Return the default Pipeline for the current context execution.

        This is only meaningful while a context file is being executed by
        ContextFile.from_str(), which sets a ContextVar to scope default
        pipelines to that execution.
        """
        state = _DEFAULT_PIPELINE_STATE.get()
        if state is None:
            state = cls._new_state()
            _DEFAULT_PIPELINE_STATE.set(state)
        state.used = True
        return state.pipeline

    @classmethod
    def set_default(cls, pipeline):
        """Set an explicit default Pipeline for the current context execution.

        When set, auto-discovered Variables and Groups are ignored; only the
        explicitly provided pipeline is compiled.
        """
        if not isinstance(pipeline, cls):
            raise TypeError("Pipeline.set_default expects a Pipeline instance")
        state = _DEFAULT_PIPELINE_STATE.get()
        if state is None:
            state = cls._new_state()
            _DEFAULT_PIPELINE_STATE.set(state)
        state.pipeline = pipeline
        state.explicit = True
        state.used = True
        return pipeline

    @property
    def name(self):
        if self._name is not None:
            return self._name

        parts = list(self.param_values) + [str(self.proposal), str(self.run_number)]
        if self._context is not None:
            parts += list(self._context.vars)
        base = "|".join(parts)
        return hashlib.sha256(base.encode("utf-8")).hexdigest()[:12]

    def copy(self):
        clone = Pipeline(
            name=self._name,
            proposal=self.proposal,
            run_number=self.run_number,
            data=self.data,
            param_values=self.param_values.copy(),
            _context=self._context,
        )
        return clone

    def add(self, *items):
        """Add Variables or Group instances to this Pipeline.

        Items can be Variables, Parameters, Group instances, dict[str, Group],
        or sequences of them.
        """
        _items = []

        def _raise_invalid(_item):
            raise TypeError(
                "Pipeline.add accepts Variable or Group instances "
                f"(or dict[str, Group], or sequences of them); got {type(_item)!r}"
            )

        def add_item(item):
            if isinstance(item, (Variable, Parameter)) or is_group_instance(item):
                _items.append(item)
                return
            if isinstance(item, (str, bytes, bytearray)):
                _raise_invalid(item)
            if isinstance(item, dict):
                for key, value in item.items():
                    if is_group_instance(value):
                        if value.name is None:
                            value.name = key
                        _items.append(value)
                    elif isinstance(value, (Parameter, Variable)):
                        _items.append(value)
                    elif isinstance(value, dict):
                        add_item(value)
                    else:
                        _raise_invalid(item)
                return
            if isinstance(item, Sequence):
                for sub in item:
                    add_item(sub)
                return
            _raise_invalid(item)

        for item in items:
            add_item(item)

        self._build_context(items=_items)
        return self

    def union(self, other, *, on_conflict="error"):
        """Return a new Pipeline containing variables from self and other.

        Variables are deduplicated by object identity only. If two different
        Variable objects share the same name, ``on_conflict`` controls what
        happens.

        Args:
            other: Pipeline to merge in.
            on_conflict: "error" (default), "left", or "right".

        Notes:
            - The returned Pipeline inherits context fields (proposal, run_number,
              data, param_values, name) from self.
            - The compiled context code is taken from self.
        """
        if not isinstance(other, Pipeline):
            raise TypeError("Pipeline.union expects a Pipeline instance")

        if on_conflict not in ("error", "left", "right"):
            raise ValueError("on_conflict must be 'error', 'left', or 'right'")

        left_ctx = self.context
        right_ctx = other.context

        vars_by_name = dict(left_ctx.contents)
        for name, var in right_ctx.contents.items():
            existing = vars_by_name.get(name)
            if existing is None:
                vars_by_name[name] = var
                continue
            if existing is var:
                continue
            if on_conflict == "error":
                raise Exception(f"Duplicate variable name {name!r}")
            if on_conflict == "right":
                vars_by_name[name] = var

        new_pipe = self.copy()
        new_pipe._context = None
        new_pipe._build_context(
            code_override=left_ctx.code,
            items=list(vars_by_name.values()),
        )
        return new_pipe

    def with_context(
            self,
            *,
            name: str | None = None,
            proposal: int | None = None,
            run_number: int | None = None,
            run_data: RunData | None = None,
            data: Any | None = None,
            param_values: dict[str, Any] | None = None,
    ):
        """Return a new Pipeline with updated context fields."""
        new_pipe = self.copy()
        if name is not None:
            new_pipe._name = name
        if proposal is not None:
            new_pipe.proposal = proposal
        if run_number is not None:
            new_pipe.run_number = run_number
        if run_data is not None:
            new_pipe.run_data = self._normalize_run_data(run_data)
        if data is not None:
            new_pipe.data = data
        if param_values is not None:
            new_pipe.param_values = dict(param_values)
        return new_pipe

    def _normalize_run_data(self, value):
        if value is None:
            return RunData.ALL
        if isinstance(value, RunData):
            return value
        return RunData(value)

    def _build_context(self, code_override=None, items: list | None = None):
        from ctxrunner import _build_context_file

        base = self._context

        vars_by_name = {}
        if base is not None:
            vars_by_name.update(base.vars)

        group_items = []
        for item in items or []:
            if isinstance(item, (Variable, Parameter)):
                existing = vars_by_name.get(item.name)
                if existing is not None and existing is not item:
                    raise GroupError(f"Duplicate variable name {item.name!r}")
                vars_by_name[item.name] = item
            elif is_group_instance(item):
                group_items.append(item)
            else:
                raise TypeError(
                    "Pipeline items must be Variable or Group instances"
                )

        if code_override is None:
            if base is not None:
                code_override = base.code
            if code_override is None:
                code_override = ""

        self._context = _build_context_file(
            vars_by_name=vars_by_name,
            code=code_override,
            group_items=group_items,
        )

        self._last_results = None
        return self._context

    @classmethod
    def from_context_file(cls, path, *, name=None):
        """Create a Pipeline from a context file on disk."""
        from ctxrunner import ContextFile

        ctx = ContextFile.from_py_file(Path(path))
        return cls(name=name, _context=ctx)

    @classmethod
    def from_str(cls, code, *, path="<string>", name=None):
        """Create a Pipeline from a context string."""
        from ctxrunner import ContextFile

        ctx = ContextFile.from_str(code, path)
        return cls(name=name, _context=ctx)

    def select(self, *, variables=(), match=(), set_params=(), run_data=None, cluster=None):
        """Return a new Pipeline filtered to a subset of variables."""
        run_data = self._normalize_run_data(run_data)
        filtered = self.context.filter(
            run_data=run_data,
            cluster=cluster,
            name_matches=match,
            variables=variables,
            set_params=set_params,
        )

        new_pipe = self.copy()
        new_pipe._context = filtered
        return new_pipe

    def execute(self, *, data=None, param_values=None):
        """Execute the Pipeline and return Results.

        If ``data`` or ``self.data`` is provided, it is passed directly to
        Variable functions as their first argument. Otherwise, ``proposal`` and
        ``run_number`` are used to open the run via ``extra_data``.
        """
        if self.proposal is None or self.run_number is None:
            raise ValueError("proposal and run_number must be set")

        ctx = self.context

        data_obj = data if data is not None else self.data
        if data_obj is None:
            import extra_data

            if any(var._data == 'proc' for var in ctx.vars.values()):
                try:
                    extra_data.open_run(self.proposal, self.run_number, data='proc')
                except FileNotFoundError:
                    log.warning("Proc data is unavailable, only raw variables will be executed.")
                    ctx = ctx.filter(run_data=RunData.RAW)

            data_obj = extra_data.open_run(self.proposal, self.run_number,
                   data=('raw' if self.run_data is RunData.RAW else 'all'))

        merged_params = dict(self.param_values)
        if param_values is not None:
            merged_params.update(dict(param_values))
        res = ctx.execute(
            data_obj, self.run_number, self.proposal, merged_params,
            label=self.name
        )
        self._last_results = res
        return res

    @property
    def results(self):
        """Return the Results from the last execution, if any."""
        return self._last_results

    @property
    def context(self):
        """Return the compiled ContextFile."""
        if self._context is None:
            self._build_context()
        return self._context

    @property
    def vars(self):
        """Return the compiled Variable mapping."""
        return self.context.vars

    @property
    def params(self):
        return self.context.params

    def vars_to_dict(self, inc_transient=False):
        """Return variable metadata suitable for database storage."""
        return self.context.vars_to_dict(inc_transient=inc_transient)


@contextmanager
def pipeline_scope():
    """Context manager that scopes default pipeline state to a context exec."""

    # Initialize default pipeline state
    token = _DEFAULT_PIPELINE_STATE.set(Pipeline._new_state())
    try:
        # yield current default pipeline state
        yield _DEFAULT_PIPELINE_STATE.get()
    finally:
        # Reset default pipeline state
        _DEFAULT_PIPELINE_STATE.reset(token)


@dataclass()
class Parameter:
    default: int | float | bool | str
    name: str | None = None
    title: str | None = None
    description: str = ""
    tags: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.default, (str, int, float, bool)):
            raise ValueError("Parameter type should be str/int/float/bool")

    def type_name(self):  # Naming scheme matching user-editable variables
        t = type(self.default)
        if t is str:
            return 'string'
        elif t is int:
            return 'integer'
        elif t is float:
            return 'number'
        elif t is bool:
            return 'boolean'
        raise ValueError(f"Unexpected parameter type {t}")
