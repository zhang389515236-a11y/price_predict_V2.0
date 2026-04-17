from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from fastmcp.client import Client


async def _call_tool(base_url: str, name: str, arguments: dict[str, Any]) -> None:
    client = Client(base_url)
    async with client:
        result = await client.call_tool(name, arguments)

    # 优先打印结构化结果，其次打印文本内容
    if result.data is not None:
        print(json.dumps(result.data, ensure_ascii=False, indent=2))
        return

    texts = []
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            texts.append(text)

    if texts:
        print("\n".join(texts))
    else:
        print(json.dumps({"content": [b.model_dump() for b in result.content]}, ensure_ascii=False, indent=2))


async def list_tools(base_url: str) -> None:
    client = Client(base_url)
    async with client:
        tools = await client.list_tools()
    for tool in tools:
        print(tool.name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MCP 客户端")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/mcp",
        help="MCP 服务地址，默认 http://127.0.0.1:8000/mcp",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-tools", help="列出服务端可用工具")

    fetch = sub.add_parser("fetch-data", help="调用 data.py 的 fetch_data 工具")
    fetch.add_argument("--query", required=True)
    fetch.add_argument("--start", required=True, help="YYYY-MM-DD")
    fetch.add_argument("--end", required=True, help="YYYY-MM-DD")
    fetch.add_argument("--frequency", required=True, help="如: 日度/月度/季度/年度")

    hit = sub.add_parser("hit-rate", help="运行命中率测试")
    hit.add_argument("--days", type=int, default=90, help="未指定起止时的回溯天数")
    hit.add_argument("--start", help="YYYY-MM-DD")
    hit.add_argument("--end", help="YYYY-MM-DD")

    call = sub.add_parser("call", help="调用任意工具")
    call.add_argument("--name", required=True, help="工具名")
    call.add_argument("--args", default="{}", help="JSON 字符串参数")

    return parser


async def main_async() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "list-tools":
        await list_tools(args.base_url)
        return

    if args.command == "fetch-data":
        await _call_tool(
            args.base_url,
            "fetch_data",
            {
                "query": args.query,
                "start_time": args.start,
                "end_time": args.end,
                "frequency": args.frequency,
            },
        )
        return

    if args.command == "hit-rate":
        await _call_tool(
            args.base_url,
            "hit_rate_test",
            {
                "days": args.days,
                "start_time": args.start,
                "end_time": args.end,
            },
        )
        return

    if args.command == "call":
        payload = json.loads(args.args)
        await _call_tool(args.base_url, args.name, payload)
        return


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
