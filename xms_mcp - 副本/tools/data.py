from typing import Optional, Any, cast
import asyncio

import httpx
from pydantic import Field, BaseModel
from loguru import logger

from main import mcp
from common.config import settings
from common.llm import CustomChatOpenAI
from prompts import jinja_env
from tools.chart import create_chart

# API基础URL（从配置文件读取）
API_BASE_URL = settings.structured_data_url


# 数据模型
class CatalogChoice(BaseModel):
    """分类选择结果"""

    l1Name: str = Field(description="一级分类名称")
    l2Name: str = Field(description="二级分类名称")
    l3Name: str = Field(description="三级分类名称")


class IndexCodeChoice(BaseModel):
    """索引代码选择结果"""

    indexCodeList: list[str] = Field(description="选中的三个indexCode")


async def fetch_catalog_table() -> list[dict]:
    """从API获取分类表信息"""
    # 从API获取分类表
    url = f"{API_BASE_URL}/indexCatalogDic/searchAggregatedCatalogDic"

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, timeout=settings.structured_data_max_wait)
            response.raise_for_status()
            data = response.json()

            if data.get("status") == 200 and data.get("data"):
                catalog_data = data.get("data", [])
                logger.info(
                    f"Catalog table fetched from API, total items: {len(catalog_data)}"
                )
                return catalog_data
            else:
                logger.error(f"Invalid response from catalog API: {data}")
                return []
    except Exception as e:
        logger.error(f"Error fetching catalog table: {e}")
        return []


async def search_by_similarity(
    query: str,
    start_time: str,
    end_time: str,
) -> dict:
    """请求语义查询接口"""
    url = f"{API_BASE_URL}/indexInfo/searchBySimilarity"
    params = {
        "text": query,
        "top": settings.structured_data_top,
        "startTime": start_time,
        "endTime": end_time,
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                url, params=params, timeout=settings.structured_data_max_wait
            )
            response.raise_for_status()
            data = response.json()
            logger.info(f"Similarity search size: {len(data['data'])}")
            return data
    except Exception as e:
        logger.error(f"Error in search_by_similarity: {e}")
        raise


async def search_by_catalog(
    l1_name: str,
    l2_name: str,
    l3_name: str,
    start_time: str,
    end_time: str,
) -> dict:
    """请求分类查询接口"""
    url = f"{API_BASE_URL}/indexInfo/searchByCatalog"
    params = {
        "l1Name": l1_name,
        "l2Name": l2_name,
        "l3Name": l3_name,
        "startTime": start_time,
        "endTime": end_time,
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                url, params=params, timeout=settings.structured_data_max_wait
            )
            response.raise_for_status()
            data = response.json()
            logger.info(f"Selected catalog size: {len(data['data'])}")
            return data
    except Exception as e:
        logger.error(f"Error in search_by_catalog: {e}")
        raise


async def search_by_index_codes(
    index_code_list: list,
    start_time: str,
    end_time: str,
) -> dict:
    """请求按数据值接口"""
    url = f"{API_BASE_URL}/indexValue/searchByIndexCodes"
    payload = {
        "indexCodeList": index_code_list,
        "startTime": start_time,
        "endTime": end_time,
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url,
                json=payload,
                timeout=settings.structured_data_max_wait,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            data = response.json()
            logger.info(f"Index codes search response: {data}")
            return data
    except Exception as e:
        logger.error(f"Error in search_by_index_codes: {e}")
        raise


def format_index_info(data: dict) -> str:
    """格式化索引信息为多行文本"""
    if data.get("status") != 200 or not data.get("data"):
        return ""

    lines = []
    for item in data.get("data", []):
        index_code = item.get("indexCode", "")
        index_name = item.get("indexName", "")
        unit_name = item.get("unitName", "")
        line = f"{index_code}|{index_name}|{unit_name}|"
        lines.append(line)

    return "\n".join(lines)


async def select_catalog_with_llm(query: str) -> tuple[str, str, str]:
    """使用LLM从分类表中选择最合适的分类"""
    # 从API获取分类表（第一次会从API获取，后续使用缓存）
    catalog_data = await fetch_catalog_table()

    if not catalog_data:
        logger.error("Failed to fetch catalog table from API")
        raise Exception("无法获取分类表数据")

    # 构造分类表文本
    catalog_text = "| l1Name | l2Name | l3Name |\n|--------|--------|--------|\n"
    for item in catalog_data:
        catalog_text += f"|{item['l1Name']}|{item['l2Name']}|{item['l3Name']}|\n"

    # 使用Jinja2模板渲染提示词
    prompt = jinja_env.get_template("catalog_choice.md").render(
        {"query": query, "catalog_table": catalog_text}
    )

    try:
        llm = CustomChatOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
        )

        # 使用结构化输出
        structured_llm = llm.with_structured_output(CatalogChoice)
        response = await structured_llm.ainvoke(prompt)
        result = cast(CatalogChoice, response)

        return (result.l1Name, result.l2Name, result.l3Name)
    except Exception as e:
        logger.error(f"Error in select_catalog_with_llm: {e}")
        raise


async def select_index_codes_with_llm(
    query: str,
    similarity_text: str,
    catalog_text: str,
) -> list[str]:
    """使用LLM从获取的索引信息中选择三个最符合的indexCode"""
    # 使用Jinja2模板渲染提示词
    prompt = jinja_env.get_template("index_code_choice.md").render(
        {
            "query": query,
            "similarity_results": similarity_text,
            "catalog_results": catalog_text,
        }
    )

    try:
        llm = CustomChatOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
        )

        # 使用结构化输出
        structured_llm = llm.with_structured_output(IndexCodeChoice)
        response = await structured_llm.ainvoke(prompt)
        result = cast(IndexCodeChoice, response)

        return result.indexCodeList
    except Exception as e:
        logger.error(f"Error in select_index_codes_with_llm: {e}")
        raise


def format_catalog_table(index_info_map: dict[str, str]) -> str:
    if not index_info_map:
        return "无数据目录"

    from common.utils import sanitize_cell

    headers = ["数据编码", "数据名称"]
    lines = [
        f"| {headers[0]} | {headers[1]} |",
        "|---|---|",
    ]

    for code, name in index_info_map.items():
        code = sanitize_cell(str(code))
        name = sanitize_cell(str(name))
        lines.append(f"| {code} | {name} |")

    return "\n".join(lines)


def format_data_table(
    data: dict,
    index_info_map: dict[str, str],
) -> str:
    """格式化数据为表格的 Markdown 表格（最小化，无多余空格）"""
    if data.get("status") != 200 or not data.get("data"):
        return "无数据"

    from common.utils import sanitize_cell

    index_data_list = data.get("data", [])

    # ===== 1. 构造表头 =====
    headers = ["日期"]
    codes = []  # 保持列顺序
    for item in index_data_list:
        code = item.get("code", "")
        name = index_info_map.get(code, code)
        headers.append(name)
        codes.append(code)

    # ===== 2. 构造 date -> code -> value 映射 =====
    date_value_map = {}
    for item in index_data_list:
        code = item.get("code", "")
        for v in item.get("values", []):
            date = v.get("dateDate")
            if not date:
                continue
            date_value_map.setdefault(date, {})[code] = v.get("indexValue", "-")

    # ===== 3. 日期排序（降序） =====
    sorted_dates = sorted(date_value_map.keys(), reverse=True)

    # ===== 4. 生成 Markdown =====
    lines = []

    # 表头
    lines.append("| " + " | ".join(sanitize_cell(h) for h in headers) + " |")
    lines.append("|---" + " |---" * (len(headers) - 1) + " |")

    # 数据行
    for date in sorted_dates:
        row = [sanitize_cell(date)]
        for code in codes:
            value = date_value_map.get(date, {}).get(code, "-")
            row.append(sanitize_cell(str(value)) if value != "-" else "-")
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)



async def _fetch_data_async(
    query: str,
    start_time: str,
    end_time: str,
) -> str:
    """异步的数据查询实现"""
    try:
        logger.info(
            f"Fetching data for query: {query}, start_time: {start_time}, end_time: {end_time}"
        )

        # 步骤1和2，并发执行语义查询和分类选择
        # 首先并发执行：语义查询 + LLM分类选择
        similarity_task, (l1_name, l2_name, l3_name) = await asyncio.gather(
            search_by_similarity(query, start_time, end_time),
            select_catalog_with_llm(query),
        )

        logger.info(f"Selected catalog: l1={l1_name}, l2={l2_name}, l3={l3_name}")

        # 进行分类查询
        catalog_task = await search_by_catalog(
            l1_name, l2_name, l3_name, start_time, end_time
        )

        # 格式化步骤1和步骤2的结果
        similarity_text = format_index_info(similarity_task)  # 语义查询结果
        catalog_text = format_index_info(catalog_task)  # 分类查询结果

        # logger.info(f"Similarity results:\n{similarity_text}")
        # logger.info(f"Catalog results:\n{catalog_text}")

        # 步骤3之前，检查是否有可用的数据
        if not similarity_text and not catalog_text:
            logger.warning(f"No data found for query: {query}")
            return "未找到相关数据，请尝试更改查询条件。"

        # 步骤3：使用LLM选择最合适的三个indexCode
        selected_codes = await select_index_codes_with_llm(
            query, similarity_text, catalog_text
        )
        if len(selected_codes) == 0:
            logger.warning(f"No data found for query: {query}")
            return "未找到相关数据，请尝试更改查询条件。"
        logger.info(f"Selected index codes: {selected_codes}")

        # 步骤3i：请求数据值
        data_response = await search_by_index_codes(
            selected_codes, start_time, end_time
        )

        # 构造索引信息映射（用于表格展示）
        index_info_map = {}

        # 从相似度搜索结果中提取
        for item in similarity_task.get("data", []):
            code = item.get("indexCode", "")
            name = item.get("indexName", "")
            unit = item.get("unitName", "")
            if code in selected_codes:
                index_info_map[code] = f"{name}[{unit}]"

        # 从分类搜索结果中提取
        for item in catalog_task.get("data", []):
            code = item.get("indexCode", "")
            name = item.get("indexName", "")
            unit = item.get("unitName", "")
            if code in selected_codes and code not in index_info_map:
                index_info_map[code] = f"{name}[{unit}]"

        # 如果某些code还没有信息，使用code本身
        for code in selected_codes:
            if code not in index_info_map:
                index_info_map[code] = code

        # 格式化数据目录和数据值表格
        catalog_table = format_catalog_table(index_info_map)
        data_table = format_data_table(data_response, index_info_map)

        # 步骤3之后，自动生成折线图和柱状图
        line_chart_id = ""
        bar_chart_id = ""
        try:
            # 生成折线图 (base_module_id=1)
            line_chart_id = await create_chart(
                base_module_id=1,
                index_codes=selected_codes,
                start_date=start_time,
                end_date=end_time,
            )
            logger.info(f"折线图生成成功，chart_id: {line_chart_id}")
        except Exception as e:
            logger.error(f"折线图生成失败: {e}")
            line_chart_id = "生成失败"

        try:
            # 生成柱状图 (base_module_id=2)
            bar_chart_id = await create_chart(
                base_module_id=2,
                index_codes=selected_codes,
                start_date=start_time,
                end_date=end_time,
            )
            logger.info(f"柱状图生成成功，chart_id: {bar_chart_id}")
        except Exception as e:
            logger.error(f"柱状图生成失败: {e}")
            bar_chart_id = "生成失败"

         # 格式化图表链接
        line_chart_markdown = f"![chart_tool]({line_chart_id})" if line_chart_id != "生成失败" else "生成失败"
        bar_chart_markdown = f"![chart_tool]({bar_chart_id})" if bar_chart_id != "生成失败" else "生成失败"

        # 组合返回结果
        result = f"## 数据目录：\n{catalog_table}\n\n## 数据值：\n{data_table}\n\n## 可视化图表\n### 折线图：\n{line_chart_markdown}\n### 柱状图：\n{bar_chart_markdown}\n"

        similarity_hit_count = 0
        catalog_hit_count = 0
        for code in selected_codes:
            if code in similarity_text:
                similarity_hit_count += 1
            if code in catalog_text:
                catalog_hit_count += 1

        logger.info(
            f"选择实体编码{selected_codes}，similarity_text命中数：{similarity_hit_count}，"
            f"catalog_text命中数，catalog_hit_count"
        )

        return result

    except Exception as e:
        logger.error(f"Error in fetch_data: {e}")
        return "数据查询失败。"


@mcp.tool()
async def fetch_data(
    query: str = Field(description="数据需求文字描述，例如：铁矿石周度到港量"),
    start_time: str = Field(description="数据起始日期，格式：YYYY-MM-DD"),
    end_time: str = Field(description="数据截至日期，格式：YYYY-MM-DD"),
    frequency: str = Field(description="数据频率，例如：日度、月度、季度、半年度、年度"),
    task_id: Optional[Any] = Field(description="任务id（可选项，不要使用该参数）"),
) -> str:
    """历史数据查询工具，查询铁矿石领域相关历史数据值，如果需要预测数据应当使用预测模型进行预测，起始和截至日期需要结合需求和当前时间判断填入"""
    return await _fetch_data_async(query+frequency, start_time, end_time)
