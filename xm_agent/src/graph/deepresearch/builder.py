from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .planner_model import Plan, StepType
from .nodes import (
    analyst_node,
    coordinator_node,
    human_feedback_node,
    planner_node,
    reporter_node,
    research_team_node,
    researcher_node,
    background_investigation_node,
)
from .types import State


def continue_to_running_research_team(state: State):
    """决定 research_team 节点的下一步跳转目标"""
    current_plan = state.get("current_plan")

    # 确保 current_plan 是 Plan 对象，而不是字符串
    if not current_plan or not isinstance(current_plan, Plan) or not current_plan.steps:
        return "planner"

    # 先判断是否是 simple_search 模式，如果是则跳过 simple_search 的逻辑
    is_simple_search = state.get("is_simple_search", False)
    if is_simple_search:
        # simple_search 模式的逻辑，所有步骤成功就跳到 reporter
        if all(step.execution_res is not None for step in current_plan.steps):
            return "reporter"

        # 查找第一个未完成的步骤
        incomplete_step = None
        for step in current_plan.steps:
            if not step.execution_res:
                incomplete_step = step
                break

        if not incomplete_step:
            # 没有未完成步骤，跳转到 reporter
            return "reporter"

        # 根据步骤类型跳转到对应的节点
        if incomplete_step.step_type == StepType.RESEARCH:
            return "researcher"
        if incomplete_step.step_type == StepType.ANALYSIS:
            return "analyst"
        return "reporter"

    # 原有逻辑：非 simple_search 模式
    if all(step.execution_res is not None for step in current_plan.steps):
        return "planner"

    # Find first incomplete step
    incomplete_step = None
    for step in current_plan.steps:
        if not step.execution_res:
            incomplete_step = step
            break

    if not incomplete_step:
        return "planner"

    if incomplete_step.step_type == StepType.RESEARCH:
        return "researcher"
    if incomplete_step.step_type == StepType.ANALYSIS:
        return "analyst"
    return "planner"


def _build_base_graph():
    """Build and return the base state graph with all nodes and edges."""
    builder = StateGraph(State)
    builder.add_edge(START, "coordinator")
    builder.add_node("coordinator", coordinator_node)
    builder.add_node("background_investigator", background_investigation_node)
    builder.add_node("planner", planner_node)
    builder.add_node("reporter", reporter_node)
    builder.add_node("research_team", research_team_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("human_feedback", human_feedback_node)
    builder.add_edge("background_investigator", "planner")
    builder.add_conditional_edges(
        "research_team",
        continue_to_running_research_team,
        ["planner", "researcher", "analyst", "reporter"],
    )
    builder.add_edge("reporter", END)
    return builder


def build_graph_with_memory():
    """Build and return the agent workflow graph with memory."""
    # Use persistent memory to save conversation history
    # TODO: be compatible with SQLite / PostgreSQL
    memory = MemorySaver()

    # build state graph
    builder = _build_base_graph()
    return builder.compile(checkpointer=memory)


def build_graph():
    """Build and return the agent workflow graph without memory."""
    # build state graph
    builder = _build_base_graph()
    return builder.compile()


graph = build_graph()
