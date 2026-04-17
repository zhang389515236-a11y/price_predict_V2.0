from tabulate import tabulate


def sanitize_cell(val: str):
    s = "" if val is None else str(val)
    # 转义竖线，避免破坏表格列
    s = s.replace("|", "\\|")
    # 统一换行并替换为 <br>
    s = s.replace("\r\n", "\n").replace("\n", "<br>")
    return s


def format_md_table(headers: tuple, data: list[dict], tablefmt: str = "github") -> str:
    sanitized = [{k: sanitize_cell(v) for k, v in row.items()} for row in data]
    return tabulate(sanitized, headers=headers, tablefmt=tablefmt, floatfmt=".2f")
