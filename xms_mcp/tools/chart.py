from datetime import date
from enum import Enum
from typing import Optional, Any

import httpx
from pydantic import Field
from loguru import logger

from main import mcp
from common.config import settings


class ChartType(str, Enum):
    line = "折线图"
    bar = "柱状图"
    multi_year_line = "分年折线图"


def get_base_module_id(chart_type: ChartType) -> int:
    """将图表类型映射为 baseModuleId"""
    mapping = {
        ChartType.line: 1,
        ChartType.bar: 2,
        ChartType.multi_year_line: 18,
    }
    return mapping.get(chart_type, 1)


async def create_chart(
    base_module_id: int,
    index_codes: list[str],
    start_date: str,
    end_date: str,
    timeout: float = None,
) -> str:
    """调用图表创建接口

    Args:
        base_module_id: 图表类型[1=折线图,2=柱状图,18=分年折线图]
        index_codes: 指标id列表
        start_date: 开始日期
        end_date: 结束日期
        timeout: 请求超时时间，默认使用配置中的 chart_max_wait

    Returns:
        图表标识符UUID
    """
    url = f"{settings.chart_url}/chart/create"
    payload = {
        "baseModuleId": base_module_id,
        "indexCodes": index_codes,
        "startDate": start_date,
        "endDate": end_date,
    }
    logger.debug(f"request payload: {payload}")

    timeout = timeout or settings.chart_max_wait

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                url,
                json=payload,
                timeout=timeout,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            data = response.json()

            if data.get("code") == 0:
                chart_id = data.get("data")
                logger.info(f"Chart created successfully, chart_id: {chart_id}")
                return chart_id
            else:
                error_msg = data.get("message", "未知错误")
                logger.error(f"Failed to create chart: {error_msg}")
                raise Exception(f"图表创建失败: {error_msg}")

        except httpx.HTTPError as e:
            logger.error(f"图表接口请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"图表接口调用异常: {e}")
            raise


@mcp.tool
async def draw_chart(
    data_code: str = Field(description="数据编码,数据库查询工具返回回调编码"),
    chart_type: ChartType = Field(description="图表类型"),
    start_time: date = Field(description="数据起始日期,格式YYYY-MM-DD"),
    end_time: date = Field(description="数据截至日期,格式YYYY-MM-DD"),
    task_id: Optional[Any] = Field(description="任务id,其他关联,不需要传此参数"),
) -> str:
    """chart图绘制工具,输出markdown格式的图片链接\n折线图、柱状图支持多个数据编码对比,数据编码使用逗号分隔\nMixxxxx,xxxx\n分年折线图仅支持单个数据编码"""
    logger.info(
        f"data_code: {data_code}, chart_type: {chart_type}, start_time: {start_time}, end_time: {end_time}"
    )

    try:
        # 映射图表类型
        base_module_id = get_base_module_id(chart_type)

        # 解析数据编码列表（逗号分隔）
        index_codes = [code.strip() for code in data_code.split(",") if code.strip()]

        if not index_codes:
            return "图表绘制失败: 数据编码不能为空"

        # 分年折线图仅支持单个数据编码
        if chart_type == ChartType.multi_year_line and len(index_codes) > 1:
            logger.warning(
                f"分年折线图仅支持单个数据编码，当前提供 {len(index_codes)} 个，将使用第一个"
            )
            index_codes = [index_codes[0]]

        # 格式化日期
        start_date = start_time.strftime("%Y-%m-%d")
        end_date = end_time.strftime("%Y-%m-%d")

        # 调用接口创建图表
        chart_id = await create_chart(
            base_module_id=base_module_id,
            index_codes=index_codes,
            start_date=start_date,
            end_date=end_date,
        )

        return f"![chart_tool]({chart_id})"

    except Exception as e:
        logger.error(f"Error in draw_chart: {e}")
        return f"图表绘制失败。"
