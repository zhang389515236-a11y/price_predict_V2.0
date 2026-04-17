from typing import Optional, Any, cast
import asyncio

from loguru import logger
from pydantic import Field, BaseModel, SecretStr
import httpx

from main import mcp
from common.utils import format_md_table
from common.config import settings
from common.error import (
    CommonError,
    PredictError,
    PredictTimeOutError,
    PredictStateError,
)
from common.llm import CustomChatOpenAI
from prompts import jinja_env


class TargetChoice(BaseModel):
    targetIds: list[int] = Field(description="选择的targetIds")


class ModelParameterChoice(BaseModel):
    planId: int = Field(description="预测的方案id")


async def fetch_model_list() -> list:
    """获取模型列表的异步函数"""
    url = settings.predict_url + "/aiAgent/getModelList"
    logger.info(f"Fetching model list from: {url}")

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url)
            response.raise_for_status()

            data = response.json()
            return data["info"]
    except Exception as e:
        logger.error(f"Unexpected error occurred: {e}")
        return []


async def trigger_predict_task(plan_id: int, agent_session_id: str) -> str:
    """触发预测任务"""
    url = settings.predict_url + "/aiAgent/triggerPredictTask"
    payload = {"planId": plan_id, "agentSessionId": agent_session_id}

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(url, params=payload)
            response.raise_for_status()

            data = response.json()
            if data.get("code") == 0:
                task_id = data.get("info")
                logger.info(f"Predict task triggered successfully, task_id: {task_id}")
                return task_id
            else:
                logger.error(f"Failed to trigger predict task: {data}")
                raise PredictError()

    except Exception as e:
        logger.error(f"Error triggering predict task: {e}")
        raise PredictError()


async def check_task_status(agent_session_id: str) -> dict:
    """检查任务状态"""
    url = settings.predict_url + "/aiAgent/checkTaskState"
    params = {"agentSessionId": agent_session_id}

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(url, params=params)
            response.raise_for_status()

            data = response.json()
            if data.get("code") == 0:
                return data.get("info", {})
            else:
                logger.error(f"Failed to check task status: {data}")
                raise PredictStateError()

    except Exception as e:
        logger.error(f"Error checking task status: {e}")
        raise PredictStateError()


async def fetch_model_data(
    plan_id: int, task_id: str, timeout: float = 30.0
) -> Optional[list]:
    """调用预测模型结果外部接口

    Args:
        plan_id: 方案id
        task_id: 任务id
        timeout: 请求超时时间，默认30秒

    Returns:
        接口响应数据
    """
    params = {"agentSessionId": task_id, "planId": plan_id}
    logger.debug(f"request params: {params}")

    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(
                f"{settings.predict_url}/aiAgent/getPredictData",
                params=params,
                timeout=timeout,
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            return response.json().get("info", [])
        except httpx.HTTPError as e:
            logger.error(f"预测模型结果API请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"预测模型结果API调用异常: {e}")
            raise


async def poll_task_status(
    plan_id: int, origin_task_id: str, max_wait_time: int = settings.predict_max_wait
) -> Optional[list]:
    """轮询任务状态，直到任务完成或超时"""
    start_time = asyncio.get_event_loop().time()

    while True:
        current_time = asyncio.get_event_loop().time()
        elapsed_time = current_time - start_time

        # 超时检查
        if elapsed_time >= max_wait_time:
            logger.error(f"Task polling timed out after {max_wait_time} seconds")
            raise PredictTimeOutError()

        task_info = await check_task_status(origin_task_id)
        if not task_info:
            logger.error("Failed to get task status")
            raise PredictStateError()

        status_code = task_info.get("code")
        if status_code == 0:  # 成功
            logger.info(f"Task completed successfully, task_id: {origin_task_id}")
            return await fetch_model_data(plan_id, origin_task_id)
        elif status_code == 2:  # 失败
            logger.error(f"Task failed, task_id: {origin_task_id}")
            raise PredictError()
        elif status_code == 1:  # 执行中
            logger.info(
                f"Task still running, waiting... (elapsed: {elapsed_time:.1f}s)"
            )
            await asyncio.sleep(settings.predict_state_check_interval)
        else:
            logger.error(f"Unknown task status code: {status_code}")
            raise PredictStateError()


def build_model_dict(model_list: list) -> tuple[dict, list]:
    """构造模型字典和target信息映射

    Returns:
        元组包含:
        - target_params_dict: key为targetName，value为(predictNum, frequency)的唯一组合列表
        - target_info_list: targetName
    """
    target_params_dict = {}
    target_names = []

    for model in model_list:
        data_name = model["dataName"]
        params = {
            "predictNum": model["predictNum"],
            "frequency": model["frequency"],
            "typeName": model["typeName"],
        }
        target_names.append(data_name)

        # 收集targetName对应的参数组合
        if data_name not in target_params_dict:
            target_params_dict[data_name] = [params]
        else:
            target_params_dict[data_name].append(params)

    return target_params_dict, list(set(target_names))


async def select_target_with_llm(query: str, target_names: list) -> TargetChoice:
    """使用LLM选择合适的targetIds"""
    llm = CustomChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=SecretStr(settings.llm_api_key),
        model=settings.llm_model,
        temperature=0.3,
    )

    structured_llm = llm.with_structured_output(TargetChoice)
    prompt = jinja_env.get_template("model_target_choice.md").render(
        {"query": query, "target_names": target_names}
    )

    result = await structured_llm.ainvoke(prompt)
    result = cast(TargetChoice, result)
    return result


async def select_model_parameters_with_llm(
    query: str, target_params: list[tuple[int, str]]
) -> ModelParameterChoice:
    """使用LLM选择合适的模型参数"""
    llm = CustomChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=SecretStr(settings.llm_api_key),
        model=settings.llm_model,
        temperature=0.3,
    )

    structured_llm = llm.with_structured_output(ModelParameterChoice)
    prompt = jinja_env.get_template("model_params_choice.md").render(
        {
            "query": query,
            "target_params": target_params,
        }
    )

    result = await structured_llm.ainvoke(prompt)
    result = cast(ModelParameterChoice, result)
    return result


async def tigger_model_predict(plan_id: int, origin_task_id: str) -> Optional[list]:
    """完整的异步预测流程"""
    logger.info(
        f"Starting async prediction flow for plan_id: {plan_id}, task_id: {origin_task_id}"
    )

    # 1. 触发预测任务
    task_id = await trigger_predict_task(plan_id, origin_task_id)

    # 2. 轮询任务状态并获取结果
    return await poll_task_status(plan_id, origin_task_id)


@mcp.tool()
async def model_choice(
    query: str = Field(
        description="进行未来预测相关的详细描述，包含需要预测的目标名称、频度（日度、月度、季度、年度），仅支持价格、供应需求等方面。例如：预测未来液态铁的周度数据"
    ),
    task_id: Optional[Any] = Field(description="任务id，无需关注，不需要传递此参数"),
) -> str:
    """根据用户预测需求，返回一个可用的预测模型"""
    logger.info("Choice available models")

    try:
        # Step 1: 获取模型列表
        model_list = await fetch_model_list()
        if not model_list:
            return "暂无可用的预测模型"

        # Step 2: 构建模型字典
        model_dict = {i["dataName"]: i["targetList"] for i in model_list}
        target_names = list(set([i["dataName"] for i in model_list]))
        target_names = [
            {"targetName": i, "targetId": idx} for idx, i in enumerate(target_names)
        ]
        target_id_name_map = {
            item["targetId"]: item["targetName"] for item in target_names
        }
        if not target_names:
            return "暂无可用的预测模型"

        # Step 3: 使用LLM选择targetId
        target_choice = await select_target_with_llm(query, target_names)
        all_targets = [i["targetId"] for i in target_names]
        target_choice_list = []
        for i in target_choice.targetIds:
            if i in all_targets:
                target_choice_list.append(i)
        if not target_choice_list:
            return "选择的目标不存在可用模型列表中"

        # Step 4: 使用LLM选择模型参数
        target_params = {}
        for i in target_choice_list:
            target_name = target_id_name_map[i]
            target_params[target_name] = model_dict[target_name]
        param_choice = await select_model_parameters_with_llm(query, target_params)

        # Step 5: 在原始模型列表中找到匹配的模型
        selected_model = None
        for model in model_list:
            for target in model["targetList"]:
                if str(param_choice.planId) == str(target["planId"]):
                    selected_model = target
                    break

        if not selected_model:
            return "无法找到匹配的预测模型"

        logger.debug(f"模型选择完成: model: {selected_model}")
        return str(selected_model)

    except Exception as e:
        logger.error(f"模型选择过程中出错: {e}")
        return "模型选择过程失败，请重试"


@mcp.tool()
async def model_predict(
    plan_id: int = Field(description="根据model_choice工具选择的planId参数"),
    real_time: bool = Field(
        description="选择是否实时运行，用户明确指明使用True，否则为False",
    ),
    task_id: Optional[Any] = Field(description="任务id，无需关注，不需要传此参数"),
) -> str:
    """调用预测模型进行预测"""
    if task_id:
        logger.info(
            f"Tigger model predict, plan_id: {plan_id} real_time: {real_time} task_id: {task_id}"
        )
        try:
            if real_time:
                result = await tigger_model_predict(plan_id, task_id)
            else:
                result = await fetch_model_data(plan_id, task_id)
            if result:
                data = [
                    {"预测日期": i["dataDate"], "预测值": i["value"]} for i in result
                ]
                headers = {i: i for i in data[-1].keys()}
                return format_md_table(headers, data)
            else:
                return "暂无预测数据"
        except CommonError as cer:
            return str(cer)
        except Exception as exp:
            logger.exception(exp)
            return "调用预测模型失败"
    else:
        logger.warning("Agent injection exception, not task_id")
        return "调用预测模型失败"
