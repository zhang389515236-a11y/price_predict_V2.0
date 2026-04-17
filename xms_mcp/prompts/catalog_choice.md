根据用户的查询需求，从以下分类中选择最合适的一行，并返回l1Name、l2Name和l3Name

# 步骤
- 分析用户的数据查询意图
- 从**分类表**中根据用户查询意图选择最匹配的分类

# 用户查询
{{ query }}

# 分类表
{{ catalog_table }}

# 输出格式

直接 `Result` 输出不带 "```json`" 的原始json格式，`Result` 遵循如下：

```ts
interface Result {
  l1Name: string;  // 一级分类标
  l2Name: string;  // 二级分类标
  l3Name: string;  // 三级分类标
}
```
