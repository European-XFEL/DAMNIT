"""Machinery to run a context file in-process

This is invoked by damnit.backend.extract_data as a subprocess,
possibly running in a different Python interpreter. It will run a context file
(or part of one) and save the results
"""

import argparse
import fnmatch
import inspect
import logging
import os
import pickle
import re
import sys
import time
import traceback
from collections import deque
from contextlib import contextmanager
from copy import copy
from datetime import timezone
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import extra_data
import extra_proposal
import h5py
import numpy as np
from damnit_ctx import (
    Cell,
    GroupBoundVariable,
    GroupError,
    Parameter,
    Pipeline,
    RunData,
    Skip,
    Variable,
    _normalize_tags,
    is_group_instance,
    pipeline_scope,
)
from damnit_exceptions import ContextFileErrors, DependencyError
from damnit_writing import save_fragment

log = logging.getLogger("ctxrunner")

THUMBNAIL_SIZE = 300 # px


def _group_name(group):
    name = group.name
    if isinstance(name, str) and name:
        return name
    if name is None:
        raise GroupError(
            f"Group instance of {type(group).__name__!r} has no name. "
            "Provide name=... or assign it to a variable in the context file."
        )
    raise GroupError(
        f"Group instance of {type(group).__name__!r} has invalid name {name!r}. "
        "Provide a non-empty string name."
    )


def _assign_group_names(context):
    # Group names can be assigned by context variable names after execution.
    # e.g.: mygroup = MyGroup() -> since MyGroup(name=...) wasn't set, 'mygroup'
    # becomes the name when the context is processed.
    # Nested groups inherit names from the attribute path. Shorter paths take
    # precedence over deeper nesting.
    pending = deque()
    candidates = {}
    expanded_depth = {}

    def _record_candidate(group, path, depth):
        group_id = id(group)
        entry = candidates.get(group_id)
        if entry is None or depth < entry["depth"]:
            candidates[group_id] = {
                "group": group,
                "depth": depth,
                "names": {path},
            }
        elif depth == entry["depth"]:
            entry["names"].add(path)

    for var_name, value in context.items():
        if var_name.startswith("__"):
            continue
        if is_group_instance(value):
            group = value
            root_name = group.name or var_name
            _record_candidate(group, root_name, 0)
            pending.append((group, root_name, 0))

    while pending:
        group, path, depth = pending.popleft()
        group_id = id(group)

        entry = candidates.get(group_id)
        if entry is None or depth != entry["depth"]:
            continue

        if expanded_depth.get(group_id) == depth:
            continue
        expanded_depth[group_id] = depth

        for attr, value in vars(group).items():
            if is_group_instance(value):
                child_path = f"{group.name or path}.{attr}"
                _record_candidate(value, child_path, depth + 1)
                pending.append((value, child_path, depth + 1))

    for entry in candidates.values():
        group = entry["group"]
        if group.name is None:
            names = sorted(entry["names"])
            if len(names) == 1:
                group.name = names[0]
            else:
                raise GroupError(
                    f"Group instance of {type(group).__name__!r} is assigned "
                    f"to multiple names {names} without an explicit name."
                )
        if group.title is None:
            group.title = group.name.replace('.', group.sep)


def _collect_group_instances(objects):
    pending = [obj for obj in objects if is_group_instance(obj)]
    groups = []
    seen_ids = set()

    while pending:
        group = pending.pop()
        group_id = id(group)
        if group_id in seen_ids:
            continue
        seen_ids.add(group_id)

        # check if group name is valid
        _group_name(group)
        groups.append(group)

        for value in vars(group).values():
            if is_group_instance(value):
                pending.append(value)

    return groups


def _collect_group_variables(group):
    vars_by_name = {}
    for cls in reversed(type(group).mro()):
        for name, value in cls.__dict__.items():
            if isinstance(value, (Variable, Parameter)):
                vars_by_name[name] = value

        # Parameters can be overridden on the group instance (to change default)
        for name, value in group.__dict__.items():
            if isinstance(value, Parameter):
                vars_by_name[name] = value

    return vars_by_name


def _make_missing_dependency_placeholder(group, name: str) -> Variable:
    """Create a fake Variable to replace missing group instances dependencies.

    The Variable name is namespaced to the group and a special __missing__
    section to make it clear in error messages that this is a placeholder for a
    missing dependency.
    """
    def _missing(run):
        return None

    var = Variable(transient=True)
    var(_missing)
    # ensure the name does not contain any glob characters
    safe_name = re.sub(r"[!?*\[\]]", "_", name)
    var.name = f'{group.name}.__missing__.{safe_name}'
    var.title = var.name
    return var


def _resolve_self_annotation(annotation: str, group):
    path = annotation.removeprefix("self#")
    target, _, remain = path.partition(".")

    if remain:
        target = getattr(group, target)
        if target is None:
            placeholder = _make_missing_dependency_placeholder(group, path)
            return f'var#{placeholder.name}', placeholder
        return _resolve_self_annotation(remain, target)

    try:
        var_ref = getattr(group, target)
    except AttributeError:
        if any(ch in target for ch in "*?["):
            # glob pattern, will be resolved by ContextRunner.
            return f'var#{group.name}.{target}', None
        raise GroupError(
            f"Attribute {target!r} on group {group.name!r} does not exist, "
            "but is referenced as a dependency in annotation."
        )

    if var_ref is None:
        placeholder = _make_missing_dependency_placeholder(group, target)
        return f'var#{placeholder.name}', placeholder

    if isinstance(var_ref, Parameter):
        return f"param#{group.name}.{var_ref.name or target}", None
    elif not isinstance(var_ref, (Variable, GroupBoundVariable)):
        raise GroupError(
            f"Attribute {target!r} on group {group.name!r} is of type "
            f"{type(var_ref).__name__!r}, but a Variable is required for a self# dependency."
        )

    return f'var#{var_ref.name}', None


def _expand_group(group):
    """Build Variables for a group instance, resolving "self#" dependencies.

    This binds each @Variable to the group instance, namespaces names and
    titles, and rewrites annotations to "var#..." dependencies.
    """
    if group.title is None:
        group.title = group.name

    var_defs: dict[str, Variable | Parameter] = _collect_group_variables(group)

    expanded = {}

    for name_in_grp, var_def in var_defs.items():
        # Create a per-instance Variable copy so name/title/annotations can be
        # rewritten without mutating the class definition.
        new_var = copy(var_def)
        new_var.name = f"{group.name}.{(var_def.name or name_in_grp)}"
        subtitle = var_def.title or var_def.name or name_in_grp
        new_var.title = f"{group.title}{group.sep}{subtitle}"
        new_var.tags = tuple(sorted(
            set(group.tags) | set(_normalize_tags(new_var.tags))
        ))
        expanded[new_var.name] = new_var

        if not isinstance(var_def, Variable):
            continue

        bound_func = var_def.func.__get__(group, type(group))
        new_var(bound_func)

        annotations = {}
        sig = inspect.signature(bound_func)
        original_annotations = getattr(var_def.func, "__annotations__", {})
        for arg_name, param in sig.parameters.items():
            annotation = original_annotations.get(arg_name, param.annotation)
            if not isinstance(annotation, str):
                continue
            if annotation.startswith("self#"):
                # Resolve group-relative dependencies, possibly across nested groups.
                resolved, placeholder = _resolve_self_annotation(annotation, group)
                annotations[arg_name] = resolved
                if placeholder is not None:
                    # missing dependency -> add placeholder Variable
                    expanded[placeholder.name] = placeholder

            else:
                annotations[arg_name] = annotation

        new_var._annotation_overrides = annotations

    return expanded


def expand_groups(
        context: dict[str, Any],
        existing_vars: dict[str, Variable] | None = None,
    ) -> dict[str, Variable]:
    """Return Variables generated from Group instances in a context file."""
    _assign_group_names(context)
    groups = _collect_group_instances(context.values())
    if not groups:
        return {}

    existing_names = set(existing_vars or {})
    seen_group_names = {}
    for group in groups:
        group_id = id(group)
        if group.name in seen_group_names and seen_group_names[group.name] != group_id:
            raise GroupError(
                f"Group name {group.name!r} is used by multiple group instances"
            )
        seen_group_names[group.name] = group_id

    expanded = {}
    for group in groups:
        group_vars = _expand_group(group)
        for var_name in group_vars:
            if var_name in existing_names or var_name in expanded:
                raise GroupError(
                    f"Duplicate variable name {var_name!r} from group "
                    f"{group.name!r}"
                )
        expanded.update(group_vars)

    return expanded


def _build_context_file(
        *,
        vars_by_name: dict[str, "Variable"],
        code: str | None,
        group_items=None,
        context=None,
):
    """Build and optionally validate a ContextFile."""
    if group_items is not None and context is not None:
        raise ValueError("Provide either group_items or context, not both")

    vars_by_name = dict(vars_by_name)

    if group_items:
        group_list = list(group_items)
        for group in group_list:
            _group_name(group)

        seen_names = {}
        for group in group_list:
            existing = seen_names.get(group.name)
            if existing is not None and existing is not group:
                raise GroupError(
                    f"Group name {group.name!r} is used by multiple group instances"
                )
            seen_names[group.name] = group

        group_context = {group.name: group for group in group_list}
        vars_by_name.update(expand_groups(group_context, vars_by_name))

    elif context is not None:
        vars_by_name.update(expand_groups(context, vars_by_name))

    ctx = ContextFile(vars_by_name, code or "")
    ctx.check()
    return ctx


def build_context_from_code(code, path):
    """Execute context code and return ContextFile."""
    context = {}
    codeobj = compile(code, path, 'exec')
    with pipeline_scope() as state:
        exec(codeobj, context)

    vars_by_name = {v.name: v for v in context.values() if isinstance(v, Variable)}
    vars_by_name |= {n: p for (n, p) in context.items() if isinstance(p, Parameter)}

    if state is None or not state.used:
        return _build_context_file(
            vars_by_name=vars_by_name,
            code=code,
            context=context,
        )

    _assign_group_names(context)
    groups = [obj for obj in context.values() if is_group_instance(obj)]
    pipe = state.pipeline
    if not state.explicit:
        pipe.add(*vars_by_name.values(), *groups)
    return pipe._build_context(code_override=code)


class ContextFile:

    def __init__(self, contents, code):
        self.contents = contents
        self.vars = {k: v for (k, v) in contents.items() if isinstance(v, Variable)}
        self.params = {k: v for (k, v) in contents.items() if isinstance(v, Parameter)}
        self.code = code

        # Check for cycles
        try:
            ordered_names = self.ordered_vars()
        except CycleError as e:
            # Tweak the error message to make it clearer
            raise CycleError(f"These Variables have cyclical dependencies, which is not allowed: {e.args[1]}") from e

        # 'Promote' variables to match characters of their dependencies
        for name in ordered_names:
            var = self.vars[name]
            deps = [self.vars[dep] for dep in self.all_dependencies(var)]
            if var._data is None and any(v.data == RunData.PROC for v in deps):
                var._data = RunData.PROC.value

            if any(v.cluster for v in deps):
                var.cluster = True

    def check(self):
        problems = []
        for name, var in self.vars.items():
            problems.extend(var.check())
            if var.data != RunData.RAW:
                continue
            proc_dependencies = [dep for dep in self.all_dependencies(var)
                                 if self.vars[dep].data == RunData.PROC]

            if proc_dependencies:
                if var.data == RunData.RAW:
                    problems.append(
                        f"Variable {name} is triggered by migration of raw data (data='raw'), "
                        f"but depends on these Variables that require proc data: {', '.join(proc_dependencies)}\n"
                        f"Remove data='raw' for {name} or change it to data='proc'"
                    )

        # Check that no variables have duplicate titles
        titles = [var.title for var in self.vars.values() if var.title is not None]
        duplicate_titles = set([title for title in titles if titles.count(title) > 1])
        if len(duplicate_titles) > 0:
            bad_variables = [name for name, var in self.vars.items()
                             if var.title in duplicate_titles]
            problems.append(
                f"These Variables have duplicate titles between them: {', '.join(bad_variables)}"
            )

        # Check that all mymdc dependencies are valid
        for name, var in self.vars.items():
            mymdc_args = var.arg_dependencies("mymdc#")
            for arg_name, annotation in mymdc_args.items():
                if annotation not in ["sample_name", "run_type", "techniques"]:
                    problems.append(f"Argument '{arg_name}' of variable '{name}' has an invalid MyMdC dependency: '{annotation}'")

        if problems:
            raise ContextFileErrors(problems)

    def prepare_param_values(self, cli_params: list[str], explicit_params: list[str]) -> dict:
        res = {}
        for p in cli_params:
            name, eq, value_s = p.partition("=")
            if not eq:
                raise ValueError(f"Malformed parameter specification {p!r}")
            if (param_spec := self.params.get(name)) is None:
                if name in explicit_params:
                    raise KeyError(f"No parameter named {name!r} in context file")
                continue  # Ignored parameters removed from context but still in DB

            t = type(param_spec.default)
            if t is str:
                res[name] = value_s
            elif (t is int) or (t is float):
                res[name] = t(value_s)
            elif t is bool:
                res[name] = (value_s.lower() == 'true')
            else:
                TypeError(f"Unexpected type {t} for parameter {name}")

        return res

    def direct_dependencies(self, variable: Variable, params=False) -> set[str]:
        """return a set of names of direct dependencies of the passed Variable.

        Includes parameter dependencies if params=True.
        """
        dependencies = set()
        for dependency in variable.arg_dependencies().values():
            # expand matching patterns to match all variable dependencies
            deps = fnmatch.filter(self.vars, dependency)
            if len(deps) == 0:
                raise KeyError(f"Missing dependency: {dependency!r} for {variable.name!r}")
            dependencies.update(deps)
        if params:
            dependencies.update(variable.arg_dependencies("param#").values())
        return dependencies

    def ordered_vars(self) -> tuple[str]:
        """
        Return a tuple of variables in the context file, topologically sorted.
        """
        ts = TopologicalSorter()

        for name, var in self.vars.items():
            ts.add(name, *self.direct_dependencies(var))

        return tuple(ts.static_order())

    def all_dependencies(self, *variables):
        """
        Return a set of names of all dependencies (direct and indirect) of the
        passed Variable's.
        """
        dependencies = set()

        for var in variables:
            var_deps = self.direct_dependencies(var)
            dependencies |= var_deps

            if len(var_deps) > 0:
                for dep_name in var_deps:
                    dependencies |= self.all_dependencies(self.vars[dep_name])

        return dependencies

    def all_dependents(self, variable_names):
        """
        Return a set of names of all dependent vars (direct and indirect) of the
        passed variable/parameter names.
        """
        found = set(variable_names)
        for var_name in self.ordered_vars():
            deps = self.direct_dependencies(self.vars[var_name], params=True)
            if found.intersection(deps):
                found.add(var_name)
        return found - set(variable_names)

    @classmethod
    def from_py_file(cls, path: Path):
        code = path.read_text()
        log.debug("Loading context from %s", path)
        return ContextFile.from_str(code, str(path.absolute()))

    @classmethod
    def from_str(cls, code: str, path='<string>'):
        ctx = build_context_from_code(code, path)
        log.debug("Loaded %d variables", len(ctx.vars))
        return ctx

    def vars_to_dict(self, inc_transient=False):
        """Get a plain dict of variable metadata to store in the database

        args:
            inc_transient (bool): include transient Variables in the dict
        """
        return {
            name: {
                'title': v.title,
                'description': v.description,
                'tags': v.tags,
                'attributes': {
                    'dependencies': sorted(self.direct_dependencies(v, params=True))
                },
                'type': None,
            }
            for (name, v) in self.vars.items()
            if not v.transient or inc_transient
        } | {
            name: {
                'title': p.title,
                'description': p.description,
                'tags': p.tags,
                'attributes': {'param_default': p.default},
                'type': p.type_name(),
            }
            for (name, p) in self.params.items()
        }

    def filter(self, run_data=RunData.ALL, cluster=None, name_matches=(), variables=(), set_params=()):
        affected_by_params  = self.all_dependents(set_params)

        new_vars = {}
        for name, var in self.vars.items():

            if not isinstance(var, Variable):
                continue

            title = var.title or name

            # If this is being triggered by a migration/calibration message for
            # raw/proc data, then only process the Variable's that require that data.
            data_match = run_data == RunData.ALL or var.data == run_data
            # Skip data tagged cluster unless we're in a dedicated Slurm job
            cluster_match = True if cluster is None else cluster == var.cluster

            if variables:  # --var: exact variable names (not titles)
                name_match = name in variables
            elif name_matches:  # --match: substring in variable titles
                name_match = any(m.lower() in title.lower() for m in name_matches)
            else:
                name_match = True  # No --var or --match specification

            param_affected = name in affected_by_params

            if data_match and cluster_match and (name_match or param_affected):
                new_vars[name] = var

        # Add back any dependencies of the selected variables
        new_vars.update({name: self.vars[name] for name in self.all_dependencies(*new_vars.values())})

        # Add back any parameters
        new_vars.update(self.params)

        return ContextFile(new_vars, self.code)

    def execute(self, run_data, run_number, proposal, param_values, *, label="") -> 'Results':
        label = f"[{label}] " if label and label != 'default' else ""
        dep_results = {'start_time':
            get_start_time(run_data) if isinstance(run_data, extra_data.DataCollection) else time.time()
        }
        res = {'start_time': Cell(dep_results['start_time'])}
        errors = {}
        metadata = None

        for name, param in self.params.items():
            param_values.setdefault(name, param.default)

        for name in self.ordered_vars():
            t0 = time.perf_counter()
            var = self.vars[name]

            try:
                kwargs = {}
                missing_deps = []
                missing_params = []

                annotations = var.annotations()
                for arg_name, param in inspect.signature(var.func).parameters.items():
                    # Not using param.annotation, because the annotation in the
                    # function def can be overridden for variables within a group.
                    annotation = annotations.get(arg_name, inspect.Parameter.empty)
                    if not isinstance(annotation, str):
                        continue

                    # Dependency within the context file
                    if annotation.startswith("var#"):
                        dep_name = annotation.removeprefix("var#")
                        match = fnmatch.filter(dep_results, dep_name)

                        if len(match) == 1 and match[0] == dep_name:
                            kwargs[arg_name] = dep_results[dep_name]
                        elif len(match) >= 1:
                            kwargs[arg_name] = {name: dep_results[name] for name in match}
                        elif param.default is inspect.Parameter.empty:
                            missing_deps.extend(fnmatch.filter(self.vars, dep_name))

                    # Input variable passed from outside
                    elif annotation.startswith("param#"):
                        param_name = annotation.removeprefix("param#")
                        if param_name in param_values:
                            kwargs[arg_name] = param_values[param_name]
                        elif param.default is inspect.Parameter.empty:
                            missing_params.append(param_name)

                    # Mymdc fields
                    elif annotation.startswith("mymdc#"):
                        if metadata is None:
                            metadata = extra_proposal.Proposal(proposal)[run_number]
                        field = annotation.removeprefix('mymdc#')
                        kwargs[arg_name] = getattr(metadata, field)()

                    elif annotation == "meta#run_number":
                        kwargs[arg_name] = run_number
                    elif annotation == "meta#proposal":
                        kwargs[arg_name] = proposal
                    elif annotation == "meta#proposal_path":
                        kwargs[arg_name] = get_proposal_path(run_data)
                    else:
                        raise RuntimeError(f"Unknown path '{annotation}' for variable '{var.title}'")

                if missing_deps:
                    log.warning(
                        "%sSkipping %s because of missing dependencies: %s",
                        label, name, ", ".join(missing_deps)
                    )
                    # get error message from transient dependencies
                    dep_errors = [(dep, errors[dep]) for dep in missing_deps if dep in errors]
                    if dep_errors:
                        errors[name] = DependencyError(dep_errors)
                        if all(isinstance(e, (Skip, extra_data.exceptions.SourceNameError)) for _, e in dep_errors):
                            errors[name] = Skip(str(errors[name]))
                    else:
                        deps = [f"{os.linesep}- '{d}'" for d in missing_deps]
                        errors[name] = Skip(f"Dependencies returned no data:{''.join(deps)}")
                    continue
                elif missing_params:
                    log.warning(
                        "%sSkipping %s because of missing parameter values: %s",
                        label, name, ", ".join(missing_params)
                    )
                    continue

                cell = var.evaluate(run_data, kwargs)
            except Exception as e:
                sys.stdout.flush()  # As in the else block
                if isinstance(e, Skip):
                    log.error("%sSkipped %s: %s", label, name, e)
                else:
                    log.error("%sCould not get data for %s", label, name, exc_info=True)
                errors[name] = e
            else:
                # When output is going to a file, stdout is block buffered, so
                # this ensures that print()-ed messages appear before the log
                # message (on stderr) that the variable has finished.
                sys.stdout.flush()
                t1 = time.perf_counter()
                log.info("%sComputed %s in %.03f s", label, name, t1 - t0)
                if not var.transient:
                    res[name] = cell
                if cell.data is not None:
                    dep_results[name] = cell.data

        # remove transient results
        for name, var in self.vars.items():
            if var.transient:
                errors.pop(name, None)

        return Results(res, errors, param_values=param_values, ctx=self)


def get_start_time(xd_run):
    ts = xd_run.select_trains(np.s_[:1]).train_timestamps()[0]

    if np.isnan(ts):
        # If the timestamp information is not present (i.e. on old files), then
        # we take the timestamp from the oldest raw file as an approximation.
        files = sorted([f.filename for f in xd_run.files if "raw" in f.filename])
        if len(files) == 0:
            # Some old proposals also copy all the non-detector data into proc,
            # in which case the DataCollection will only open the proc files. In
            # this case we fall back to the timestamp of the proc files, which
            # should be pretty close to the timestamp of the raw files.
            files = sorted([f.filename for f in xd_run.files])
        first_file = Path(files[0])

        # Use the modified timestamp
        return first_file.stat().st_mtime
    else:
        # Convert np datetime64 [ns] -> [us] -> datetime -> float  :-/
        return np.datetime64(ts, 'us').item().replace(tzinfo=timezone.utc).timestamp()


def extract_error_info(exc_type, e, tb):
    lineno = -1
    offset = 0

    if isinstance(e, SyntaxError):
        # SyntaxError and its child classes are special, their
        # tracebacks don't include the line number.
        lineno = e.lineno
        offset = e.offset - 1
    else:
        # Look for the frame with a filename matching the context
        for frame in traceback.extract_tb(tb):
            if frame.filename == "<string>":
                lineno = frame.lineno
                break

    stacktrace = "".join(traceback.format_exception(exc_type, e, tb))
    return (stacktrace, lineno, offset)


def get_proposal_path(xd_run) -> str:
    if isinstance(xd_run, extra_data.DataCollection):
        files = [f.filename for f in xd_run.files]
        p = Path(files[0])

        return Path(*p.parts[:-3])
    return ""


@contextmanager
def add_to_h5_file(path) -> h5py.File:
    """Open the file with exponential backoff if it's locked"""
    ex = None

    f = None
    for i in range(6):
        try:
            f = h5py.File(path, 'a')
            break
        except BlockingIOError as e:
            # File is locked for writing; wait 1, 2, 4, ... seconds
            time.sleep(2 ** i)
            ex = e

    if f is not None:
        try:
            yield f
        finally:
            f.close()

            if os.stat(path).st_uid == os.getuid():
                os.chmod(path, 0o666)
    elif ex is not None:
        # This should only be reached after all attempts to open the file failed
        raise ex


class Results:
    def __init__(self, cells, errors, param_values, ctx):
        self.cells = cells
        self.errors = errors
        self.param_values = param_values
        self.ctx = ctx

    def save(self, damnit_dir: Path, proposal: int, run: int):
        return save_fragment(
            damnit_dir, proposal, run,
            vars=self.cells,
            errors=self.errors,
            param_values=self.param_values,
            provenance="context.py"
        )


def mock_run():
    run = MagicMock()
    run.files = [MagicMock(filename="/tmp/foo/bar.h5")]
    run.train_ids = np.arange(10)

    def select_trains(train_slice):
        return run

    run.select_trains.side_effect = select_trains

    def train_timestamps():
        return np.array(run.train_ids + 1493892000000000000,
                        dtype="datetime64[ns]")

    run.train_timestamps.side_effect = train_timestamps

    return run


def main(argv=None):
    # Set umask to let created files have 0o666 permissions by default
    os.umask(0)

    ap = argparse.ArgumentParser()
    subparsers = ap.add_subparsers(required=True, dest="subcmd")

    exec_ap = subparsers.add_parser("exec", help="Execute context file on a run")
    exec_ap.add_argument('proposal', type=int)
    exec_ap.add_argument('run', type=int)
    exec_ap.add_argument('run_data', choices=('raw', 'proc', 'all'))
    exec_ap.add_argument('--mock', action='store_true')
    exec_ap.add_argument('--cluster-job', action="store_true")
    exec_ap.add_argument('--match', action="append", default=[])
    exec_ap.add_argument('--var', action="append", default=[])
    exec_ap.add_argument('--param', action="append", default=[])
    # Names for explicitly given/modified parameters when reprocessing
    exec_ap.add_argument('--param-explicit', action="append", default=[])
    exec_ap.add_argument('--record-output', type=Path)

    ctx_ap = subparsers.add_parser("ctx", help="Evaluate context file and pickle it to a file")
    ctx_ap.add_argument("context_file", type=Path)
    ctx_ap.add_argument("out_file", type=Path)

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.subcmd == "exec":
        if args.mock:
            log.info("Using mock run for testing")
        log.info("proposal=%d, run=%d, run_data=%s, cluster_job=%s%s%s",
                 args.proposal, args.run, args.run_data, args.cluster_job,
                 f", match={args.match}" if args.match else "",
                 f", var={args.var}" if args.var else "")

        pipe_whole = Pipeline.from_context_file(
            Path('context.py')
        ).with_context(
            proposal=args.proposal,
            run_number=args.run,
            run_data=args.run_data,
            name="default"
        )
        param_values = pipe_whole._context.prepare_param_values(
            args.param, args.param_explicit
        )

        sel = pipe_whole.select(
            run_data=RunData(args.run_data),
            cluster=args.cluster_job,
            match=args.match,
            variables=args.var,
            set_params=args.param_explicit,
        )
        log.info(
            "Using %d variables (of %d) from context file%s: %s",
            len(sel.vars),
            len(pipe_whole.vars),
            "" if args.cluster_job else " (cluster variables will be processed later)",
            sorted(sel.vars),
        )

        if args.mock:
            res = sel.execute(data=mock_run())
        else:
            res = sel.execute(param_values=param_values)

        frag_path = res.save(Path.cwd(), args.proposal, args.run)
        if args.record_output:
            args.record_output.write_text(str(frag_path) + "\n")
    elif args.subcmd == "ctx":
        error_info = None

        try:
            pipe = Pipeline.from_context_file(args.context_file)
            ctx = pipe.context

            # Strip the functions from the Variable's, these cannot always be
            # pickled.
            for var in ctx.vars.values():
                # Save the annotations before discarding the function
                # TODO: find a cleaner way to do this
                if var._annotation_overrides is None:
                    var._annotation_overrides = var.annotations()
                var.func = None
        except Exception:
            ctx = None
            error_info = extract_error_info(*sys.exc_info())

        args.out_file.write_bytes(pickle.dumps((ctx, error_info)))


if __name__ == '__main__':
    main()
