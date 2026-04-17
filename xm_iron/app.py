"""
XM Iron - 铁矿石AI预测系统
主应用入口
"""
from flask import Flask, render_template, request, jsonify, session
from datetime import datetime
import uuid

app = Flask(__name__)
app.secret_key = 'xm_iron_secret_key_2024'

# 模拟数据存储
chat_sessions = {}
admin_data = []

# 初始化一些模拟数据
def init_mock_data():
    global admin_data
    admin_data = [
        {
            "id": 1,
            "name": "价格预测_铁矿石_PBF_Model1",
            "model": "ModelPriceForward",
            "status": "运行中",
            "created_at": "2025-02-17 10:48",
            "actions": ["详情", "暂停"]
        },
        {
            "id": 2,
            "name": "供需平衡_铁矿石_需求",
            "model": "ModelDemandForward",
            "status": "运行中",
            "created_at": "2024-10-01 15:19:59",
            "actions": ["详情", "暂停"]
        },
        {
            "id": 3,
            "name": "供应_澳洲铁矿_供应",
            "model": "ModelSupplyForward",
            "status": "运行中",
            "created_at": "2025-02-01 12:32:45",
            "actions": ["详情", "暂停"]
        },
    ]

init_mock_data()

@app.route('/')
def index():
    """前端聊天页面"""
    return render_template('chat.html')

@app.route('/admin')
def admin():
    """后台管理页面"""
    return render_template('admin.html')

@app.route('/api/chat/new', methods=['POST'])
def new_chat():
    """创建新对话"""
    session_id = str(uuid.uuid4())
    chat_sessions[session_id] = {
        'id': session_id,
        'messages': [],
        'created_at': datetime.now().isoformat()
    }
    return jsonify({'session_id': session_id})

@app.route('/api/chat/send', methods=['POST'])
def send_message():
    """发送消息"""
    data = request.json
    session_id = data.get('session_id')
    message = data.get('message')
    scenario = data.get('scenario', '价格预测')
    
    if session_id not in chat_sessions:
        return jsonify({'error': '会话不存在'}), 404
    
    # 保存用户消息
    chat_sessions[session_id]['messages'].append({
        'role': 'user',
        'content': message,
        'timestamp': datetime.now().isoformat()
    })
    
    # 模拟AI回复
    ai_response = generate_ai_response(message, scenario)
    chat_sessions[session_id]['messages'].append({
        'role': 'assistant',
        'content': ai_response,
        'timestamp': datetime.now().isoformat()
    })
    
    return jsonify({
        'response': ai_response,
        'session_id': session_id
    })

@app.route('/api/chat/history/<session_id>', methods=['GET'])
def get_history(session_id):
    """获取对话历史"""
    if session_id not in chat_sessions:
        return jsonify({'error': '会话不存在'}), 404
    
    return jsonify(chat_sessions[session_id])

@app.route('/api/admin/data', methods=['GET'])
def get_admin_data():
    """获取后台数据列表"""
    page = int(request.args.get('page', 1))
    page_size = int(request.args.get('page_size', 10))
    
    start = (page - 1) * page_size
    end = start + page_size
    
    return jsonify({
        'data': admin_data[start:end],
        'total': len(admin_data),
        'page': page,
        'page_size': page_size
    })

@app.route('/api/admin/data/<int:data_id>', methods=['DELETE'])
def delete_data(data_id):
    """删除数据"""
    global admin_data
    admin_data = [d for d in admin_data if d['id'] != data_id]
    return jsonify({'success': True})

@app.route('/api/admin/data/<int:data_id>/action', methods=['POST'])
def data_action(data_id):
    """执行数据操作（详情、暂停等）"""
    action = request.json.get('action')
    data_item = next((d for d in admin_data if d['id'] == data_id), None)
    
    if not data_item:
        return jsonify({'error': '数据不存在'}), 404
    
    if action == '暂停':
        data_item['status'] = '已暂停'
    elif action == '启动':
        data_item['status'] = '运行中'
    
    return jsonify({'success': True, 'data': data_item})

def generate_ai_response(message, scenario):
    """生成AI回复（模拟）"""
    responses = {
        '价格预测': f'根据当前市场数据分析，针对您的问题"{message}"，铁矿石价格预测如下：\n\n预计未来一周价格将在当前基础上波动±3%，主要影响因素包括：\n1. 澳洲发货量\n2. 中国港口库存\n3. 钢厂需求变化',
        '供需平衡': f'关于"{message}"的供需平衡分析：\n\n当前供需处于相对平衡状态，供应端澳洲、巴西发货稳定，需求端钢厂开工率维持在较高水平。',
        '供应分析': f'供应分析结果：\n\n针对"{message}"，当前主要供应国发货情况：\n- 澳洲：周度发货量约1800万吨\n- 巴西：周度发货量约600万吨',
        '需求分析': f'需求分析：\n\n关于"{message}"，当前需求端表现：\n- 钢厂开工率：85%\n- 日均铁水产量：240万吨\n- 港口库存：1.3亿吨',
        '产研报告': f'产研报告生成中...\n\n针对"{message}"的深度分析报告将包含：\n1. 市场现状\n2. 供需分析\n3. 价格走势\n4. 投资建议'
    }
    
    return responses.get(scenario, f'收到您的问题：{message}。正在为您分析...')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
