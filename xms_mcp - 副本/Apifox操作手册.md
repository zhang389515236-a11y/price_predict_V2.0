# Apifox测试data.py命中率 - 完整操作手册

## 📌 前置准备

### 1. 确认后端服务可用
在浏览器或Postman中测试：
```
http://192.168.0.138/dssapi/dataquery/indexCatalogDic/searchAggregatedCatalogDic
```
如果返回JSON数据，说明服务正常。

### 2. 准备测试数据
| 测试场景 | 查询文本 | 预期分类 |
|---------|---------|---------|
| 场景1 | 铁矿石日度到港量 | 铁矿石/供应/到港量 |
| 场景2 | 螺纹钢价格 | 钢材/价格/螺纹钢 |
| 场景3 | 焦煤库存 | 煤炭/库存/焦煤 |

---

## 🔧 Apifox配置步骤

### 步骤1: 创建项目和环境

1. **新建项目**
   - 项目名称：`data.py命中率测试`

2. **创建环境**（点击左侧"环境管理"）
   - 环境名称：`开发环境`
   - 添加变量：
     ```
     BASE_URL = http://192.168.0.138/dssapi/dataquery
     START_TIME = 2024-10-01
     END_TIME = 2025-01-31
     QUERY_TEXT = 铁矿石日度到港量
     ```

### 步骤2: 创建接口（共4个）

#### 接口1: 语义查询 ⭐
```
名称: 1-语义查询
方法: GET
URL: {{BASE_URL}}/indexInfo/searchBySimilarity

Query参数:
├─ text: {{QUERY_TEXT}}
├─ top: 10
├─ startTime: {{START_TIME}}
└─ endTime: {{END_TIME}}

后置操作（脚本）:
```javascript
// 保存语义查询结果
const res = pm.response.json();
if (res.status === 200 && res.data) {
    const codes = res.data.map(item => item.indexCode);
    pm.environment.set('similarity_codes', JSON.stringify(codes));
    pm.environment.set('similarity_count', codes.length);
    
    console.log('✅ 语义查询成功');
    console.log('返回数量:', codes.length);
    console.log('indexCode列表:', codes);
}
```

#### 接口2: 获取分类表
```
名称: 2-获取分类表
方法: GET
URL: {{BASE_URL}}/indexCatalogDic/searchAggregatedCatalogDic

后置操作（脚本）:
```javascript
const res = pm.response.json();
if (res.status === 200 && res.data) {
    console.log('✅ 分类表获取成功');
    console.log('分类数量:', res.data.length);
    
    // 显示前5个分类示例
    res.data.slice(0, 5).forEach(item => {
        console.log(`${item.l1Name} > ${item.l2Name} > ${item.l3Name}`);
    });
}
```

#### 接口3: 分类查询 ⭐
```
名称: 3-分类查询
方法: GET
URL: {{BASE_URL}}/indexInfo/searchByCatalog

Query参数:
├─ l1Name: 铁矿石
├─ l2Name: 供应
├─ l3Name: 到港量
├─ startTime: {{START_TIME}}
└─ endTime: {{END_TIME}}

后置操作（脚本）:
```javascript
// 保存分类查询结果
const res = pm.response.json();
if (res.status === 200 && res.data) {
    const codes = res.data.map(item => item.indexCode);
    pm.environment.set('catalog_codes', JSON.stringify(codes));
    pm.environment.set('catalog_count', codes.length);
    
    console.log('✅ 分类查询成功');
    console.log('返回数量:', codes.length);
    console.log('indexCode列表:', codes);
}
```

#### 接口4: 计算命中率 ⭐⭐⭐
```
名称: 4-计算命中率
方法: 不需要（纯脚本）

前置操作（脚本）:
```javascript
console.log('\n' + '='.repeat(60));
console.log('📊 命中率计算');
console.log('='.repeat(60));

// 获取之前保存的数据
const similarityCodes = JSON.parse(pm.environment.get('similarity_codes') || '[]');
const catalogCodes = JSON.parse(pm.environment.get('catalog_codes') || '[]');

console.log('\n📌 数据来源:');
console.log(`语义查询: ${similarityCodes.length}条`);
console.log(`分类查询: ${catalogCodes.length}条`);

// ⚠️ 这里需要手动指定LLM选择的3个代码
// 实际使用时，这应该是LLM返回的结果
// 现在我们模拟选择：取语义查询前2个 + 分类查询第1个
const selectedCodes = [
    similarityCodes[0],
    similarityCodes[1],
    catalogCodes[0]
].filter(Boolean);

console.log('\n🎯 LLM选择的代码:', selectedCodes);

// 计算命中情况
let similarityHit = 0;
let catalogHit = 0;
let bothHit = 0;

console.log('\n📋 命中详情:');
selectedCodes.forEach((code, index) => {
    const inSimilarity = similarityCodes.includes(code);
    const inCatalog = catalogCodes.includes(code);
    
    if (inSimilarity) similarityHit++;
    if (inCatalog) catalogHit++;
    if (inSimilarity && inCatalog) bothHit++;
    
    const status = inSimilarity && inCatalog ? '✅ 双重命中' : 
                   inSimilarity ? '🔵 语义命中' : 
                   inCatalog ? '🟢 分类命中' : '❌ 未命中';
    
    console.log(`  [${index + 1}] ${code}: ${status}`);
});

// 计算命中率
const similarityRate = (similarityHit / selectedCodes.length * 100).toFixed(2);
const catalogRate = (catalogHit / selectedCodes.length * 100).toFixed(2);

console.log('\n' + '='.repeat(60));
console.log('📈 命中率统计:');
console.log('='.repeat(60));
console.log(`语义查询命中: ${similarityHit}/${selectedCodes.length} (${similarityRate}%)`);
console.log(`分类查询命中: ${catalogHit}/${selectedCodes.length} (${catalogRate}%)`);
console.log(`双重命中: ${bothHit}/${selectedCodes.length}`);

// 结论
console.log('\n💡 结论:');
if (parseFloat(similarityRate) > parseFloat(catalogRate)) {
    console.log(`   语义查询更优，高出 ${(parseFloat(similarityRate) - parseFloat(catalogRate)).toFixed(2)}%`);
} else if (parseFloat(catalogRate) > parseFloat(similarityRate)) {
    console.log(`   分类查询更优，高出 ${(parseFloat(catalogRate) - parseFloat(similarityRate)).toFixed(2)}%`);
} else {
    console.log('   两种方式命中率相同');
}

console.log('='.repeat(60) + '\n');

// 保存结果供后续使用
pm.environment.set('similarity_hit_rate', similarityRate);
pm.environment.set('catalog_hit_rate', catalogRate);
pm.environment.set('test_result', JSON.stringify({
    query: pm.environment.get('QUERY_TEXT'),
    similarityRate,
    catalogRate,
    selectedCodes,
    timestamp: new Date().toISOString()
}));
```

---

## 🚀 执行测试

### 方式1: 手动逐个执行（推荐新手）

1. **执行接口1** - 语义查询
   - 点击"发送"
   - 查看控制台输出，确认返回了indexCode列表

2. **执行接口2** - 获取分类表
   - 点击"发送"
   - 查看分类结构，确定接口3要用的分类参数

3. **执行接口3** - 分类查询
   - 根据查询文本，修改l1Name、l2Name、l3Name
   - 点击"发送"
   - 查看控制台输出

4. **执行接口4** - 计算命中率
   - 点击"前置操作"标签
   - 点击"运行脚本"
   - 查看控制台的命中率统计

### 方式2: 创建测试集合（批量测试）

1. **创建测试集合**
   - 点击左侧"测试管理" → "新建测试集合"
   - 名称：`命中率测试集合`

2. **添加测试用例**
   - 测试用例1：铁矿石日度到港量
     - 步骤1: 执行接口1（设置QUERY_TEXT=铁矿石日度到港量）
     - 步骤2: 执行接口2
     - 步骤3: 执行接口3（l1=铁矿石, l2=供应, l3=到港量）
     - 步骤4: 执行接口4
   
   - 测试用例2：螺纹钢价格
     - 步骤1: 执行接口1（设置QUERY_TEXT=螺纹钢价格）
     - 步骤2: 执行接口2
     - 步骤3: 执行接口3（l1=钢材, l2=价格, l3=螺纹钢）
     - 步骤4: 执行接口4

3. **运行测试集合**
   - 点击"运行"
   - 查看测试报告

---

## 📊 记录测试结果

### Excel表格模板

创建Excel文件，包含以下列：

| 序号 | 测试时间 | 查询文本 | 分类(L1/L2/L3) | 语义查询数 | 分类查询数 | 选中代码 | 语义命中 | 分类命中 | 语义命中率 | 分类命中率 | 优势方 | 备注 |
|-----|---------|---------|---------------|-----------|-----------|---------|---------|---------|-----------|-----------|--------|------|
| 1 | 2025-01-31 14:30 | 铁矿石日度到港量 | 铁矿石/供应/到港量 | 15 | 8 | CODE1,CODE2,CODE3 | 2 | 3 | 66.7% | 100% | 分类 | |
| 2 | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

### 记录方法

每次测试后，从Apifox控制台复制以下信息：
1. 语义查询返回数量
2. 分类查询返回数量
3. 选中的代码
4. 命中率统计

---

## 🎯 测试场景建议

### 基础测试（10个）
1. 铁矿石日度到港量
2. 铁矿石周度到港量
3. 铁矿石月度产量
4. 铁矿石价格指数
5. 螺纹钢价格
6. 热轧卷板库存
7. 焦煤价格
8. 焦炭产量
9. 动力煤库存
10. 钢材出口量

### 边界测试（5个）
1. 铁矿石（过于简单）
2. 铁矿石相关数据（模糊）
3. 铁矿石日度周度月度到港量产量（过于复杂）
4. 天气预报（无关查询）
5. 股票价格（无关查询）

---

## ⚠️ 注意事项

### 1. LLM选择代码的问题
**当前方案的局限**：接口4中的`selectedCodes`是手动模拟的，不是真实的LLM选择结果。

**解决方案**：
- **方案A**（简化）：手动从两个结果中选择3个最相关的代码
- **方案B**（完整）：调用LLM API，让它真实选择（需要额外配置）

### 2. 分类参数的确定
每个查询需要手动确定l1Name、l2Name、l3Name。

**建议**：
- 先执行接口2，查看所有分类
- 根据查询文本，选择最合适的分类
- 或者使用LLM自动选择（需要调用LLM API）

### 3. 测试频率
避免请求过快，建议每次测试间隔1-2秒。

---

## 🔍 结果分析

### 预期结果

根据经验，可能出现以下情况：

1. **分类查询命中率更高（60-80%）**
   - 原因：分类体系明确，结果精准
   - 适用：明确的、标准的查询

2. **语义查询命中率更高（60-80%）**
   - 原因：语义理解能力强
   - 适用：模糊的、口语化的查询

3. **两者互补（各40-60%）**
   - 原因：各有优势
   - 建议：保持双路查询策略

### 优化建议

根据测试结果：

- 如果**分类查询**明显更优 → 增加分类查询的权重
- 如果**语义查询**明显更优 → 增加语义查询的权重
- 如果**两者互补** → 保持当前策略，优化LLM选择逻辑

---

## 🚀 快速开始（5分钟版）

1. **打开Apifox**，创建项目

2. **创建4个接口**（复制上面的配置）

3. **执行测试**：
   ```
   接口1 → 接口2 → 接口3 → 接口4
   ```

4. **查看结果**：
   - 在接口4的控制台查看命中率统计

5. **记录到Excel**

6. **重复步骤3-5**，测试不同的查询文本

---

## 📞 常见问题

### Q1: 后端服务连接失败怎么办？
A: 检查网络连接，确认服务地址正确，尝试在浏览器中访问。

### Q2: 如何确定分类参数？
A: 先执行接口2查看所有分类，然后根据查询文本选择最合适的。

### Q3: 命中率为0怎么办？
A: 检查selectedCodes是否正确，确认它们确实应该在结果中。

### Q4: 如何批量测试？
A: 使用Apifox的测试集合功能，或者使用Python脚本（test_data_hit_rate.py）。

---

## 📚 相关文件

- `测试方案文档.md` - 详细的测试方案
- `test_data_hit_rate.py` - Python自动化测试脚本
- `apifox_test_collection.json` - Apifox导入配置

---

**祝测试顺利！** 🎉
