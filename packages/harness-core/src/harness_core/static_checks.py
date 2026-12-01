"""Static checks a module file must pass before it is ever executed (FR-21, NFR-4).

The checks are deliberately conservative: a module is a small file of pure functions
over JSON-like data, so anything that reaches for the interpreter, the file system or
the network is rejected here, before the sandbox gets a second chance to stop it.
"""

import ast
from dataclasses import dataclass

from harness_core.contract import HOOK_ARITY, HOOK_NAMES

MAX_SOURCE_CHARS = 24_000

FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "open",
        "print",
        "quit",
        "setattr",
        "type",
        "vars",
    }
)

# Dunder methods a helper class may define. Reading dunder attributes is never allowed.
ALLOWED_DUNDER_DEFS = frozenset({"__init__", "__repr__", "__eq__", "__hash__", "__lt__", "__len__", "__iter__", "__contains__"})


@dataclass(frozen=True)
class CheckIssue:
    code: str
    message: str
    line: int = 0

    def __str__(self) -> str:
        where = f" (line {self.line})" if self.line else ""
        return f"[{self.code}] {self.message}{where}"


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


class _Visitor(ast.NodeVisitor):
    def __init__(self, allowed_imports: frozenset[str]) -> None:
        self.allowed_imports = allowed_imports
        self.issues: list[CheckIssue] = []

    def _add(self, code: str, message: str, node: ast.AST) -> None:
        self.issues.append(CheckIssue(code, message, getattr(node, "lineno", 0)))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] not in self.allowed_imports:
                self._add("import", f"import of {alias.name!r} is not on the allow-list", node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level or module.split(".")[0] not in self.allowed_imports:
            self._add("import", f"import from {module or '.'!r} is not on the allow-list", node)
        for alias in node.names:
            if alias.name == "*" or _is_dunder(alias.name):
                self._add("import", f"importing {alias.name!r} is not allowed", node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES or _is_dunder(node.id):
            self._add("forbidden-name", f"use of {node.id!r} is not allowed", node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_dunder(node.attr) or node.attr.startswith("_"):
            self._add("forbidden-attr", f"access to attribute {node.attr!r} is not allowed", node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if _is_dunder(node.name) and node.name not in ALLOWED_DUNDER_DEFS:
            self._add("forbidden-name", f"defining {node.name!r} is not allowed", node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._add("async", "async functions are not allowed", node)

    def visit_Await(self, node: ast.Await) -> None:
        self._add("async", "await is not allowed", node)

    def visit_Global(self, node: ast.Global) -> None:
        self._add("global", "global statements are not allowed; use state['memory']", node)


def _check_top_level(tree: ast.Module, issues: list[CheckIssue]) -> None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                continue
            if node.name not in HOOK_NAMES:
                issues.append(
                    CheckIssue(
                        "contract",
                        f"public function {node.name!r} is not a hook; prefix helpers with '_'",
                        node.lineno,
                    )
                )
                continue
            args = node.args
            arity = len(args.posonlyargs) + len(args.args)
            if arity != HOOK_ARITY[node.name] or args.vararg or args.kwarg or args.kwonlyargs or args.defaults or node.decorator_list:
                issues.append(
                    CheckIssue(
                        "contract",
                        f"{node.name} must take exactly {HOOK_ARITY[node.name]} plain positional arguments",
                        node.lineno,
                    )
                )
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                issues.append(CheckIssue("contract", "helper classes must be private ('_' prefix)", node.lineno))
        elif isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            continue
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # docstring
        else:
            issues.append(
                CheckIssue(
                    "top-level",
                    f"top-level {type(node).__name__} is not allowed; only imports, constants and defs",
                    getattr(node, "lineno", 0),
                )
            )


def check_module_source(source: str, allowed_imports: tuple[str, ...] | frozenset[str]) -> list[CheckIssue]:
    """Return every problem found in a module file. An empty list means it may be loaded."""
    if len(source) > MAX_SOURCE_CHARS:
        return [CheckIssue("size", f"module exceeds {MAX_SOURCE_CHARS} characters")]
    if "\x00" in source:
        return [CheckIssue("syntax", "module contains a NUL byte")]
    try:
        tree = ast.parse(source)
        compile(tree, "<module>", "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        return [CheckIssue("syntax", f"does not compile: {exc}", getattr(exc, "lineno", 0) or 0)]
    visitor = _Visitor(frozenset(allowed_imports))
    visitor.visit(tree)
    _check_top_level(tree, visitor.issues)
    return sorted(visitor.issues, key=lambda issue: (issue.line, issue.code))


def defined_hooks(source: str) -> tuple[str, ...]:
    """Names of the hooks a module file defines, in contract order."""
    tree = ast.parse(source)
    names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    return tuple(hook for hook in HOOK_NAMES if hook in names)
