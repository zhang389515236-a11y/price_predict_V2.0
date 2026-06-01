"""
data.py 模块命中率测试脚本

测试目标：
1. 测试不同查询条件下的命中率
2. 统计 similarity 和 catalog 两种方式的命中情况
3. 分析哪种方式命中率更高
"""

import asyncio
import json
from datetime import datetime, timedelta
from typing import List, Dict
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tools.data import (
    search_by_similarity,
    search_by_catalog,
    select_catalog_with_llm,
    select_index_codes_with_llm,
    format_index_info,
)
from common.logger import logger


class HitRateTest:
    """命中率测试类"""

    def __init__(self):
        self.test_results = []
        self.total_tests = 0
        self.similarity_hits = 0
        self.catalog_hits = 0
        self.both_hits = 0
        self.no_hits = 0

    def create_test_cases(self) -> List[Dict]:
        """构造测试用例"""
        # 计算时间范围 - 可以修改这里的天数
        end_date = datetime.now()
        start_date = end_date - timedelta(days=90)  # 改成你想要的天数，比如30、60、180
        
        # 或者使用固定日期
        # start_date = datetime(2024, 10, 1)  # 固定开始日期
        # end_date = datetime(2025, 1, 31)    # 固定结束日期

        test_cases = [
            # 芯片相关查询
            {
                "query": "芯片月度出货量",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["芯片", "出货", "出货量"],
            },
            {
                "query": "芯片周度产能利用率",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["芯片", "产能"],
            },
            {
                "query": "芯片月度产量",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["芯片", "产量"],
            },
            {
                "query": "芯片价格指数",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["芯片", "价格", "指数"],
            },
            {
                "query": "芯片库存数据",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["芯片", "库存"],
            },
            # 晶圆/半导体相关查询
            {
                "query": "晶圆产能数据",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["晶圆", "产能"],
            },
            {
                "query": "存储芯片报价",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["存储", "报价"],
            },
            # 设备/材料相关查询
            {
                "query": "GPU芯片价格走势",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["GPU", "价格"],
            },
            {
                "query": "半导体设备出货量",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["半导体", "设备", "出货"],
            },
            # 边界测试
            {
                "query": "芯片",
                "start_time": start_date.strftime("%Y-%m-%d"),
                "end_time": end_date.strftime("%Y-%m-%d"),
                "expected_keywords": ["芯片"],
            },
        ]

        return test_cases

    async def test_single_query(self, test_case: Dict) -> Dict:
        """测试单个查询"""
        query = test_case["query"]
        start_time = test_case["start_time"]
        end_time = test_case["end_time"]

        logger.info(f"\n{'='*60}")
        logger.info(f"测试查询: {query}")
        logger.info(f"时间范围: {start_time} ~ {end_time}")
        logger.info(f"{'='*60}")

        result = {
            "query": query,
            "start_time": start_time,
            "end_time": end_time,
            "similarity_count": 0,
            "catalog_count": 0,
            "selected_codes": [],
            "similarity_codes": [],
            "catalog_codes": [],
            "similarity_hit_count": 0,
            "catalog_hit_count": 0,
            "both_hit_count": 0,
            "hit_rate": 0.0,
            "error": None,
        }

        try:
            # 步骤1: 并发执行语义查询和分类选择
            similarity_task, (l1_name, l2_name, l3_name) = await asyncio.gather(
                search_by_similarity(query, start_time, end_time),
                select_catalog_with_llm(query),
            )

            logger.info(f"LLM选择的分类: l1={l1_name}, l2={l2_name}, l3={l3_name}")

            # 步骤2: 分类查询
            catalog_task = await search_by_catalog(
                l1_name, l2_name, l3_name, start_time, end_time
            )

            # 格式化结果
            similarity_text = format_index_info(similarity_task)
            catalog_text = format_index_info(catalog_task)

            result["similarity_count"] = len(similarity_task.get("data", []))
            result["catalog_count"] = len(catalog_task.get("data", []))

            logger.info(f"语义查询返回数量: {result['similarity_count']}")
            logger.info(f"分类查询返回数量: {result['catalog_count']}")

            if not similarity_text and not catalog_text:
                logger.warning("两种方式都未找到数据")
                result["error"] = "未找到数据"
                return result

            # 步骤3: LLM选择indexCode
            selected_codes = await select_index_codes_with_llm(
                query, similarity_text, catalog_text
            )

            result["selected_codes"] = selected_codes
            logger.info(f"LLM选择的indexCode: {selected_codes}")

            # 统计命中情况
            similarity_codes = set()
            catalog_codes = set()

            for item in similarity_task.get("data", []):
                code = item.get("indexCode", "")
                if code:
                    similarity_codes.add(code)

            for item in catalog_task.get("data", []):
                code = item.get("indexCode", "")
                if code:
                    catalog_codes.add(code)

            result["similarity_codes"] = sorted(similarity_codes)
            result["catalog_codes"] = sorted(catalog_codes)

            overlap = similarity_codes & catalog_codes
            union = similarity_codes | catalog_codes
            similarity_only = similarity_codes - catalog_codes
            catalog_only = catalog_codes - similarity_codes

            result["overlap_count"] = len(overlap)
            result["union_count"] = len(union)
            result["similarity_only_count"] = len(similarity_only)
            result["catalog_only_count"] = len(catalog_only)
            result["overlap_rate"] = (len(overlap) / len(union) * 100) if len(union) > 0 else 0.0

            # 计算命中数
            for code in selected_codes:
                in_similarity = code in similarity_codes
                in_catalog = code in catalog_codes

                if in_similarity:
                    result["similarity_hit_count"] += 1
                if in_catalog:
                    result["catalog_hit_count"] += 1
                if in_similarity and in_catalog:
                    result["both_hit_count"] += 1

            # 计算命中率
            if len(selected_codes) > 0:
                result["hit_rate"] = (
                    result["similarity_hit_count"] + result["catalog_hit_count"]
                ) / (len(selected_codes) * 2) * 100

            logger.info(f"语义查询命中数: {result['similarity_hit_count']}/{len(selected_codes)}")
            logger.info(f"分类查询命中数: {result['catalog_hit_count']}/{len(selected_codes)}")
            logger.info(f"两者都命中数: {result['both_hit_count']}/{len(selected_codes)}")
            logger.info(f"综合命中率: {result['hit_rate']:.2f}%")

        except Exception as e:
            logger.error(f"测试出错: {e}")
            result["error"] = str(e)

        return result

    async def run_all_tests(self):
        """运行所有测试"""
        test_cases = self.create_test_cases()
        self.total_tests = len(test_cases)

        logger.info(f"\n开始测试，共 {self.total_tests} 个测试用例\n")

        for i, test_case in enumerate(test_cases, 1):
            logger.info(f"\n[{i}/{self.total_tests}] 执行测试...")
            result = await self.test_single_query(test_case)
            self.test_results.append(result)

            # 统计
            if result["similarity_hit_count"] > 0 and result["catalog_hit_count"] > 0:
                self.both_hits += 1
            elif result["similarity_hit_count"] > 0:
                self.similarity_hits += 1
            elif result["catalog_hit_count"] > 0:
                self.catalog_hits += 1
            else:
                self.no_hits += 1

            # 短暂延迟，避免请求过快
            await asyncio.sleep(1)

    def generate_report(self):
        """生成测试报告"""
        logger.info("\n" + "=" * 80)
        logger.info("测试报告")
        logger.info("=" * 80)

        total_similarity_only = 0
        total_catalog_only = 0
        total_overlap = 0
        total_union = 0
        total_similarity_count = 0
        total_catalog_count = 0

        # 总体统计
        logger.info(f"\n总测试数: {self.total_tests}")
        logger.info(f"两者都命中: {self.both_hits} ({self.both_hits/self.total_tests*100:.1f}%)")
        logger.info(f"仅语义命中: {self.similarity_hits} ({self.similarity_hits/self.total_tests*100:.1f}%)")
        logger.info(f"仅分类命中: {self.catalog_hits} ({self.catalog_hits/self.total_tests*100:.1f}%)")
        logger.info(f"都未命中: {self.no_hits} ({self.no_hits/self.total_tests*100:.1f}%)")

        # 详细结果
        logger.info("\n详细测试结果:")
        logger.info("-" * 80)

        total_similarity_hit = 0
        total_catalog_hit = 0
        total_selected = 0

        for i, result in enumerate(self.test_results, 1):
            logger.info(f"\n[{i}] {result['query']}")
            logger.info(f"    语义查询: {result['similarity_count']}条 -> 命中{result['similarity_hit_count']}个")
            logger.info(f"    分类查询: {result['catalog_count']}条 -> 命中{result['catalog_hit_count']}个")
            logger.info(f"    选中代码: {result['selected_codes']}")
            logger.info(f"    综合命中率: {result['hit_rate']:.2f}%")

            if result["error"]:
                logger.info(f"    错误: {result['error']}")

            total_similarity_hit += result["similarity_hit_count"]
            total_catalog_hit += result["catalog_hit_count"]
            total_selected += len(result["selected_codes"])

            similarity_set = set(result.get("similarity_codes", []))
            catalog_set = set(result.get("catalog_codes", []))
            overlap = similarity_set & catalog_set
            union = similarity_set | catalog_set
            similarity_only = similarity_set - catalog_set
            catalog_only = catalog_set - similarity_set

            total_similarity_only += len(similarity_only)
            total_catalog_only += len(catalog_only)
            total_overlap += len(overlap)
            total_union += len(union)
            total_similarity_count += len(similarity_set)
            total_catalog_count += len(catalog_set)

            if len(union) > 0:
                overlap_rate = len(overlap) / len(union) * 100
                logger.info(
                    f"    Overlap (intersection/union): {overlap_rate:.2f}% | intersection {len(overlap)} union {len(union)}"
                )
                logger.info(
                    f"    Complement contribution: similarity-only {len(similarity_only)} / catalog-only {len(catalog_only)}"
                )

        # 总体命中率
        logger.info("\n" + "=" * 80)
        logger.info("总体命中率统计:")
        logger.info("=" * 80)

        if total_selected > 0:
            similarity_rate = total_similarity_hit / total_selected * 100
            catalog_rate = total_catalog_hit / total_selected * 100

            if total_union > 0:
                overall_overlap_rate = total_overlap / total_union * 100
                logger.info(
                    f"Overall overlap (intersection/union): {overall_overlap_rate:.2f}% | intersection {total_overlap} union {total_union}"
                )
                logger.info(
                    f"Overall complement: similarity-only {total_similarity_only} / catalog-only {total_catalog_only}"
                )

            logger.info(f"语义查询总命中率: {similarity_rate:.2f}% ({total_similarity_hit}/{total_selected})")
            logger.info(f"分类查询总命中率: {catalog_rate:.2f}% ({total_catalog_hit}/{total_selected})")

            if similarity_rate > catalog_rate:
                logger.info(f"\n结论: 语义查询命中率更高，高出 {similarity_rate - catalog_rate:.2f}%")
            elif catalog_rate > similarity_rate:
                logger.info(f"\n结论: 分类查询命中率更高，高出 {catalog_rate - similarity_rate:.2f}%")
            else:
                logger.info("\n结论: 两种方式命中率相同")

        # 保存结果到JSON
        with open("hit_rate_test_results.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": {
                        "total_tests": self.total_tests,
                        "both_hits": self.both_hits,
                        "similarity_only_hits": self.similarity_hits,
                        "catalog_only_hits": self.catalog_hits,
                        "no_hits": self.no_hits,
                        "total_similarity_hit": total_similarity_hit,
                        "total_catalog_hit": total_catalog_hit,
                        "total_selected": total_selected,
                        "total_similarity_candidates": total_similarity_count,
                        "total_catalog_candidates": total_catalog_count,
                        "total_overlap_candidates": total_overlap,
                        "total_union_candidates": total_union,
                        "total_similarity_only_candidates": total_similarity_only,
                        "total_catalog_only_candidates": total_catalog_only,
                        "overall_overlap_rate": f"{(total_overlap / total_union * 100):.2f}%" if total_union > 0 else "0%",
                        "similarity_rate": f"{total_similarity_hit / total_selected * 100:.2f}%" if total_selected > 0 else "0%",
                        "catalog_rate": f"{total_catalog_hit / total_selected * 100:.2f}%" if total_selected > 0 else "0%",
                    },
"details": self.test_results,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        logger.info("\n测试结果已保存到: hit_rate_test_results.json")


async def main():
    """主函数"""
    tester = HitRateTest()
    await tester.run_all_tests()
    tester.generate_report()


if __name__ == "__main__":
    asyncio.run(main())
