from typing import Optional, Any, Dict
import httpx
from datetime import datetime

from pydantic import Field, SecretStr
from loguru import logger

from main import mcp
from common.llm import CustomChatOpenAI
from common.config import settings
from prompts import jinja_env


async def call_knowledge_base_api(
    content: str, topK: int = 20, reRank: int = 1, timeout: float = 30.0
) -> list:
    """调用知识库外部接口

    Args:
        content: 查询内容
        topK: 返回结果数量，默认20
        reRank: 是否重排序，默认1
        timeout: 请求超时时间，默认30秒

    Returns:
        接口响应数据
    """
    data = {"content": content, "topK": topK, "reRank": reRank}
    logger.debug(f"request data: {data}")

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{settings.knowledge_url}/knowledge-base/search",
                json=data,
                timeout=timeout,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            return response.json()["data"]
        except httpx.HTTPError as e:
            logger.error(f"知识库API请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"知识库API调用异常: {e}")
            raise


async def call_knowledge_graph_api(
    name: str,
    current: int = 1,
    size: int = 10,
    is_semantic: bool = True,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """调用知识图谱外部接口

    Args:
        name: 查询名称
        current: 当前页，默认0
        size: 每页数量，默认10
        is_semantic: 是否语义搜索，默认True
        timeout: 请求超时时间，默认30秒

    Returns:
        接口响应数据

    """
    params = {
        "current": current,
        "size": size,
        "name": name,
        "isSemantic": str(is_semantic).lower(),
    }
    logger.debug(f"request params: {params}")

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(
                f"{settings.knowledge_url}/api/graph/searchall",
                params=params,
                timeout=timeout,
                headers={"Accept": "application/json"},
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"知识图谱API请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"知识图谱API调用异常: {e}")
            raise

async def convert_text_to_entities(text: str, timeout: float = 30.0) -> Dict[str, Any]:
    """调用文本转换为实体接口

    Args:
        text: 原始文本内容
        timeout: 请求超时时间，默认30秒

    Returns:
        接口响应数据，包含提取的实体列表
    """
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{settings.knowledge_url}/api/graph/test/convert",
                content=text,
                timeout=timeout,
                headers={"Content-Type": "text/plain; charset=utf-8"},
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"文本转换实体API请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"文本转换实体API调用异常: {e}")
            raise


def process_knowledge_graph_result(graph_data: Dict[str, Any]) -> Dict[str, Any]:
    """处理知识图谱查询结果，返回结构化字典数据

    Args:
        graph_data: 知识图谱API返回的数据

    Returns:
        包含格式化文本的字典，有entity和relations key
    """
    if (
        not graph_data.get("data")
        or not graph_data["data"].get("vertex")
        or not graph_data["data"].get("edge")
    ):
        return {
            "entities": "",
            "properties": "",
            "relations": "",
        }

    vertices = graph_data["data"]["vertex"]
    edges = graph_data["data"]["edge"]

    # 第一步：识别在edge中出现的所有顶点ID（这些顶点有关系关联关系）
    connected_vertex_ids = set()
    for edge in edges:
        if edge.get("label") == "impact_on":
            out_id = edge.get("outVertexId")
            in_id = edge.get("inVertexId")
            if out_id:
                connected_vertex_ids.add(out_id)
            if in_id:
                connected_vertex_ids.add(in_id)

    # 第二步：构建顶点映射关系，智能过滤
    vertex_map = {}
    kept_vertices = []
    for vertex in vertices:
        vertex_id = vertex["id"]
        score = vertex.get("score", 0.0)

        # 保留策略：有edge关联的顶点总是保留，无关联的顶点才用score过滤
        if vertex_id in connected_vertex_ids or (
            score and score >= settings.knowledge_graph_score
        ):
            vertex_map[vertex_id] = {
                "name": vertex["name"],
                "label": vertex["label"],
                "properties": vertex.get("properties", {}),
                "score": score,
            }
            kept_vertices.append(vertex)

    # 处理实体部分
    entity_lines = ["## 相关实体"]
    entity_properties = ["## 相关实体属性"]
    for vertex in kept_vertices:
        name = vertex["name"]
        label = vertex["label"]
        props = vertex.get("properties", {})
        if settings.knowledge_graph_props_key:
            clean_props = {k: props.get(k) for k in settings.knowledge_graph_props_key}
        else:
            clean_props = props

        entity_line = f"- **{name}** ({label})"
        entity_lines.append(entity_line)
        entity_properties.append(f"- **{name}**: {clean_props}")

    if len(entity_lines) == 1:  # 只有标题
        entity_lines.append("暂无相关实体")

    # 处理关系部分
    relation_lines = ["## 实体关系"]
    for edge in edges:
        if edge.get("label") == "impact_on":
            out_id = edge["outVertexId"]
            in_id = edge["inVertexId"]

            if out_id in vertex_map and in_id in vertex_map:
                from_name = vertex_map[out_id]["name"]
                to_name = vertex_map[in_id]["name"]
                props = edge.get("properties", {})
                relation_desc = props.get("description", f"{from_name}影响{to_name}")

                relation_line = (
                    f"- **{from_name}** -影响-\u003e **{to_name}**: {relation_desc}"
                )
                relation_lines.append(relation_line)

    if len(relation_lines) == 1:  # 只有标题
        relation_lines.append("暂无相关关系")

    return {
        "entities": "\n".join(entity_lines),
        "properties": "\n".join(entity_properties),
        "relations": "\n".join(relation_lines),
    }


async def knowledge_summarize(
    query: str,
    knowledge_result: Optional[list] = None,
    structured_graph: Optional[dict] = None,
) -> str:
    """对知识库、知识图谱的结果化数据进行智能总结分析

    Args:
        query: 用户原始问题
        knowledge_result: 知识库查询的相似数据
        structured_graph: process_knowledge_graph_result函数返回的结构化数据，
                         包含entities和relations两个key，值为格式化文本

    Returns:
        str: LLM生成的自然语言总结，包含对实体关系的综合分析和商业洞察

    Notes:
        - 使用配置的LLM模型进行异步调用
        - 通过jinja模板渲染生成提示词
        - temperature设置为0.3以保证结果的稳定性和准确性
        - 该函数能将结构化的知识图谱数据转化为易读的自然语言描述
    """
    llm = CustomChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=SecretStr(settings.llm_api_key),
        model=settings.llm_model,
        temperature=0.3,
    )

    prompt = jinja_env.get_template("knowledge_summarize.md").render(
        {
            "query": query,
            "knowledge": knowledge_result,
            "structured_graph": structured_graph,
            "CURRENT_TIME": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

    result = await llm.ainvoke(prompt)
    return str(result.content)


@mcp.tool()
async def fetch_knowledge(
    query: str = Field(description="进行知识检索的问题描述"),
    task_id: Optional[Any] = Field(description="任务id，无需关注，不需要传此参数"),
) -> str:
    """
    专业知识库搜索工具，知识范围包含背景信息、参考资料或上下文证据等。
    """
    logger.info(f"query: {query}, task_id: {task_id}")
    try:
        knowledge_result = await call_knowledge_base_api(
            query,
            topK=settings.knowledge_base_top * 2,
            reRank=settings.knowledge_base_top,
            timeout=settings.knowledge_max_wait,
        )
        if settings.knowledge_enable_base_summary:
            summarize_result = await knowledge_summarize(
                query, knowledge_result=knowledge_result
            )
            return summarize_result
        else:
            return "\n\n".join([i.get("content", "") for i in knowledge_result])
    except Exception:
        return "知识库查询失败"


@mcp.tool()
async def fetch_graph(
    query: str = Field(description="进行知识图谱检索的实体"),
    task_id: Optional[Any] = Field(description="任务id，无需关注，不需要传此参数"),
) -> str:
    """
    使用此工具从知识图谱中检索实体、关系和结构化事实。探索多个实体之间的关系，并在知识图谱上进行多跳推理。
    """
    logger.info(f"query: {query}, task_id: {task_id}")
    try:
        result = await call_knowledge_graph_api(
            query,
            size=settings.knowledge_graph_size,
            current=settings.knowledge_graph_current,
            timeout=settings.knowledge_max_wait,
        )
        structured_data = process_knowledge_graph_result(result)
        if settings.knowledge_enable_graph_summary:
            summarize_result = await knowledge_summarize(
                query, structured_graph=structured_data
            )
            return summarize_result
        else:
            return (
                structured_data["entities"]
                + "\n\n"
                + structured_data["properties"]
                + "\n\n"
                + structured_data["relations"]
            )
    except Exception:
        return "知识图谱查询失败"


@mcp.tool
async def fetch_background(
    query: str = Field(description="需要背景查询的描述"),
    task_id: Optional[Any] = Field(description="任务id，无需关注，不需要传此参数"),
) -> str:
    """
    根据查询问题返回整体行业背景知识
    """
    logger.info(f"query: {query}, task_id: {task_id}")

    knowledge_result = []
    graph_result = {}
    try:
        knowledge_result = await call_knowledge_base_api(
            query,
            topK=settings.knowledge_bg_base_top * 2,
            reRank=settings.knowledge_bg_base_top,
            timeout=settings.knowledge_max_wait,
        )
        graph_result = await call_knowledge_graph_api(
            query,
            size=settings.knowledge_bg_graph_size,
            current=settings.knowledge_bg_graph_current,
            timeout=settings.knowledge_max_wait,
        )
    except Exception as e:
        logger.warning(f"fetch_background error: {e}")

    if not knowledge_result and not graph_result:
        return "暂无数据"
    else:
        try:
            # 处理知识图谱结果
            structured_graph = process_knowledge_graph_result(graph_result)
            # 根据并行结果生成总结
            summarize_result = await knowledge_summarize(
                query, knowledge_result, structured_graph
            )
            return summarize_result
        except Exception:
            return "背景调查获取失败"
