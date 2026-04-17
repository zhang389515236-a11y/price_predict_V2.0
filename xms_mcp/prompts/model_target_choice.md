根据用户的预测需求，从以下targetName中选择一个最合适的targetId

# 步骤
- 分析用户的查询意图
- 从**可用的预测目标**中根据targetName选择最相关的3个的targetId

# 用户查询
{{ query }}

# 可用的预测目标
{{ target_names }}

# 输出格式

直接 `Result` 输出不带 "```json" 的原始json格式，`Result` 说明如下：

```ts
interface Result {
  targetIds: integer[];  // 最符合用户需求预测目标Id
}
```
