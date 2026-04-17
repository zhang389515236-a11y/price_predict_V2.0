基于用户的原始查询意图，从模型参数组合中选择最合适的**唯一**planId

# 用户查询
{{ query }}

# 模型参数

{% for key, value in target_params.items() %}
- {{ key }}: {{ value }}
{% endfor %}

# 输出格式

直接 `Result` 输出不带 "```json" 的原始json格式，`Result` 说明如下：

```ts
interface Result {
  planId: integer;  // 最符合用户需求的预测模型方案id
}
```
