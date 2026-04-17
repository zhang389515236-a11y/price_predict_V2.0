import csv
from pathlib import Path
import itertools
from typing import List, Dict, Any


def mock_model_list() -> List[Dict[str, Any]]:
    csv_path = Path(__file__).parent / "mock_data" / "predict_target.csv"

    if not csv_path.exists():
        return []

    data_names = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            target = row.get("target", "").strip()
            dim = row.get("dim", "").strip()
            if target and dim:
                data_name = f"{target}-{dim}"
                data_names.add(data_name)

    frequency_codes = ["day", "week", "month"]
    predict_nums = [4, 7]
    type_names = ["供应", "需求"]

    combinations = list(itertools.product(frequency_codes, predict_nums, type_names))

    result = []
    target_id = 1

    for data_name in sorted(data_names):
        target_list = []

        for freq, pred_num, type_name in combinations:
            target_entry = {
                "frequencyCode": freq,
                "targetId": target_id,
                "targetName": "",
                "predictNum": pred_num,
                "typeName": type_name,
                "planDesc": "",
                "planId": target_id,
            }
            target_list.append(target_entry)
            target_id += 1

        result.append({"dataName": data_name, "targetList": target_list})

    return result
