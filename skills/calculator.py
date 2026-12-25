"""
Calculator skill — safe arithmetic expression evaluator.

Uses Python's ast module so no arbitrary code can be executed.
Supports: + - * / ** % // and parentheses.
"""
import ast
import operator

from langchain_core.tools import tool

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


# The most bits a whole number may have on the way to an answer: 60,000
# digits, worked out in milliseconds. A power is worked out in one go that
# nothing can interrupt, and nothing else of him runs meanwhile, so one past
# this is refused before it is begun. An answer has a lower bound of its own:
# Python writes out 4,300 digits at most.
MOST_BITS = 200_000


class TooLarge(ValueError):
    """A number too large to work out, or to write out."""


def _bounded(op, left, right) -> None:
    """Refuses a power or a product of whole numbers past MOST_BITS. One with
    a fraction in it ends in an OverflowError of its own."""
    if not (isinstance(left, int) and isinstance(right, int)):
        return
    if op is ast.Pow:
        # 0, 1 and -1 stay as small whatever the power.
        large = right > 0 and abs(left) > 1 and right * abs(left).bit_length() > MOST_BITS
    else:
        large = op is ast.Mult and left.bit_length() + right.bit_length() > MOST_BITS
    if large:
        raise TooLarge()


def _work_out(op, left, right):
    _bounded(op, left, right)
    return _OPS[op](left, right)


def _remainder(a, b, m):
    """`a ** b % m`. Of whole numbers it goes by way of small ones: the power
    may be too large to work out where what is left of it isn't."""
    if (all(isinstance(n, int) for n in (a, b, m)) and b >= 0 and m
            and b.bit_length() * m.bit_length() ** 2 <= 10 ** 9):    # some 10 ms
        return pow(a, b, m)
    return _work_out(ast.Mod, _work_out(ast.Pow, a, b), m)


def _eval(node):
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal type: {type(node.value).__name__}")
        return node.value
    elif isinstance(node, ast.BinOp):
        op = type(node.op)
        if op not in _OPS:
            raise ValueError(f"Unsupported operator: {op.__name__}")
        if op is ast.Mod and isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Pow):
            return _remainder(_eval(node.left.left), _eval(node.left.right), _eval(node.right))
        return _work_out(op, _eval(node.left), _eval(node.right))
    elif isinstance(node, ast.UnaryOp):
        op = type(node.op)
        if op not in _OPS:
            raise ValueError(f"Unsupported unary operator: {op.__name__}")
        return _OPS[op](_eval(node.operand))
    else:
        raise ValueError(f"Unsupported expression: {type(node).__name__}")


@tool(parse_docstring=True)
def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical expression and return the result.
    Supports +, -, *, /, ** (power), % (modulo), // (floor division), and parentheses.

    Args:
        expression: A math expression such as '2 + 2', '(10 * 5) / 2', or '2 ** 10'.

    Returns:
        string: The expression and its result, e.g. '2 ** 10 = 1024'.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval(tree.body)
        # Format cleanly: show int if result is a whole number
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        try:
            return f"{expression} = {result}"
        except ValueError:
            raise TooLarge() from None
    except TooLarge:
        # Said so that it isn't asked for again.
        return f"The answer to '{expression}' is too large to work out and write down, however it is asked for."
    except ZeroDivisionError:
        return f"Error: division by zero in '{expression}'"
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


def register() -> dict:
    return {
        "calculate": (calculate, "Evaluate a mathematical expression (+, -, *, /, **, %, //)."),
    }
