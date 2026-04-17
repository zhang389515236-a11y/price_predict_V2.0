import ast
import operator
import math
from typing import Optional, Any

from pydantic import Field
from loguru import logger

from main import mcp

# 允许的操作符
SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

# 允许的函数
SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "max": max,
    "min": min,
}


class SafeEval(ast.NodeVisitor):
    def visit_BinOp(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        return SAFE_OPERATORS[type(node.op)](left, right)

    def visit_UnaryOp(self, node):
        return SAFE_OPERATORS[type(node.op)](self.visit(node.operand))

    def visit_Call(self, node):
        func = node.func.id
        if func not in SAFE_FUNCTIONS:
            raise ValueError(f"Function {func} not allowed")
        args = [self.visit(arg) for arg in node.args]
        return SAFE_FUNCTIONS[func](*args)

    def visit_Num(self, node):  # Python 3.7及以下
        return node.n

    def visit_Constant(self, node):  # Python 3.8+
        return node.value

    def visit_Name(self, node):
        raise ValueError(f"Variable {node.id} not allowed")


@mcp.tool()
def simple_formula(
    formula: str = Field(description="待计算的数学公式"),
    task_id: Optional[Any] = Field(description="任务id，无需关注，不需要传此参数"),
) -> str:
    """计算数学公式的结果

    Args:
        formula: 待计算的数学公式
    """
    logger.info(f"Formula input: {formula}, task_id: {task_id}")
    try:
        tree = ast.parse(formula, mode="eval")
        return str(SafeEval().visit(tree.body))
    except Exception:
        return "计算公式存在问题，请仔细检查"


@mcp.tool()
def compare(
    x: float = Field(description="待比较大小的第一个数"),
    y: float = Field(description="待比较大小的第二个数"),
    task_id: Optional[Any] = Field(description="任务id，无需关注，不需要传此参数"),
) -> str:
    """比较两个数字的大小，返回详细的比较结果

    Args:
        x: 第一个数字
        y: 第二个数字

    """
    logger.info(f"compare input: {x, y}, task_id: {task_id}")
    try:
        if x > y:
            return f"{x} 大于 {y}"
        elif x < y:
            return f"{x} 小于 {y}"
        else:
            return f"{x} 等于 {y}"
    except Exception:
        return "特对比项数据存在问题"
