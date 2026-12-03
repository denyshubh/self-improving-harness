"""Exact decimal calculator behind the ``calculate`` tool (FR-3).

Expressions are parsed with :mod:`ast` and evaluated over ``Decimal`` only: numbers,
``+ - * /``, parentheses, unary minus and a few named functions. Nothing else in the
Python grammar is accepted, so the tool cannot be used to run code.
"""

import ast
from collections.abc import Callable
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, DivisionByZero, InvalidOperation, localcontext

MAX_EXPRESSION_CHARS = 8_000
MAX_NODES = 4_000
MAX_DIGITS = 40


class CalculationError(ValueError):
    """The expression is malformed, unsupported or out of range."""


def _round(value: Decimal, places: Decimal = Decimal(0)) -> Decimal:
    if places != places.to_integral_value() or not 0 <= places <= 12:
        raise CalculationError("round() places must be an integer between 0 and 12")
    return value.quantize(Decimal(1).scaleb(-int(places)), rounding=ROUND_HALF_UP)


_FUNCTIONS: dict[str, Callable[..., Decimal]] = {
    "round": _round,
    "abs": lambda value: abs(value),
    "floor": lambda value: value.to_integral_value(rounding=ROUND_FLOOR),
    "ceil": lambda value: value.to_integral_value(rounding=ROUND_CEILING),
    "min": lambda *values: min(values),
    "max": lambda *values: max(values),
    "sum": lambda *values: sum(values, Decimal(0)),
}


def _evaluate(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculationError("only numbers are allowed")
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _evaluate(node.operand)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        raise CalculationError("only + - * / are supported")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        func = _FUNCTIONS.get(node.func.id)
        if func is None:
            raise CalculationError(f"unknown function {node.func.id!r}; use {sorted(_FUNCTIONS)}")
        if not node.args:
            raise CalculationError(f"{node.func.id}() needs at least one argument")
        try:
            return func(*[_evaluate(arg) for arg in node.args])
        except TypeError as exc:
            raise CalculationError(f"wrong arguments for {node.func.id}()") from exc
    raise CalculationError("unsupported expression; use numbers, + - * /, parentheses and round/abs/min/max/sum")


def calculate(expression: str) -> str:
    """Evaluate ``expression`` exactly and return the result as a plain decimal string."""
    if not expression.strip() or len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculationError("expression is empty or too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise CalculationError("expression could not be parsed") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalculationError("expression is too complex")
    with localcontext() as context:
        context.prec = 60
        try:
            result = _evaluate(tree)
        except (InvalidOperation, DivisionByZero, ZeroDivisionError) as exc:
            raise CalculationError("invalid arithmetic (division by zero?)") from exc
        if not result.is_finite() or result.adjusted() > MAX_DIGITS:
            raise CalculationError("result is out of range")
        if result == result.to_integral_value():
            return str(int(result))
        return format(result.quantize(Decimal(1).scaleb(-12)).normalize(), "f")
