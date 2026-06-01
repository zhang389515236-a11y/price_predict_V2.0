# 芯片AI预测系统

## 项目简介

芯片AI预测系统是一个面向半导体行业的 AI 预测与分析平台，提供智能对话和数据管理功能。

## 功能特性

### 1. 前端聊天页面 (/)
- AI智能体对话界面
- 多场景支持：
  - 价格预测
  - 供需分析
  - 产能分析
  - 库存分析
  - 行业研报
- 聊天历史记录
- 快捷操作按钮

### 2. 后台管理页面 (/admin)
- 数据列表展示
- 搜索和筛选功能
- 数据状态管理（运行/暂停）
- 数据详情查看
- 数据删除功能
- 分页功能

## 技术栈

- **后端**: Flask (Python Web框架)
- **前端**: HTML5 + CSS3 + JavaScript (原生)
- **UI设计**: 响应式设计，现代化界面

## 安装和运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行应用

```bash
python app.py
```

### 3. 访问应用

- 前端聊天页面: http://localhost:5001/
- 后台管理页面: http://localhost:5001/admin

## 项目结构

```
xm_iron/
├── app.py                  # Flask应用主文件
├── templates/              # HTML模板目录
│   ├── chat.html          # 前端聊天页面
│   └── admin.html         # 后台管理页面
├── requirements.txt        # Python依赖
└── README.md              # 项目说明
```

## API接口

### 聊天相关
- `POST /api/chat/new` - 创建新对话
- `POST /api/chat/send` - 发送消息
- `GET /api/chat/history/<session_id>` - 获取对话历史

### 管理相关
- `GET /api/admin/data` - 获取数据列表
- `DELETE /api/admin/data/<id>` - 删除数据
- `POST /api/admin/data/<id>/action` - 执行数据操作

## 页面截图

### 前端聊天页面
- 左侧边栏：场景选择和聊天历史
- 主区域：对话界面
- 底部：消息输入和快捷操作

### 后台管理页面
- 左侧边栏：功能菜单
- 主区域：数据表格和操作
- 顶部：搜索和筛选工具栏

## 开发说明

### 自定义场景
在 `app.py` 的场景路由与响应逻辑中添加新的芯片行业场景能力。

### 扩展功能
- 可以连接真实的AI模型API
- 可以连接数据库存储数据
- 可以添加用户认证系统

## 注意事项

- 当前版本使用模拟数据，生产环境需要连接真实芯片行业数据源
- AI 回复为模拟响应，需要集成真实的行业模型与知识库
- 建议在生产环境中使用 HTTPS 并补充认证、授权和审计能力

## 版本信息

- 版本: 1.0.0
- 更新日期: 2026-06-01

## 许可证

MIT License
