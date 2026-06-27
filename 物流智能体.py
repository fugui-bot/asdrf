import os
import random
import requests
import smtplib  # 发送邮件的包
from email.mime.text import MIMEText
import json
import pymysql  # pip install pymysql
import gradio as gr
# 大模型相关包
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from zhipuai import ZhipuAI

# ===================== 数据库连接模块 =====================
def get_conn():
    # 数据库连接
    return pymysql.connect(
        host="localhost",
        user="root",
        password="123",
        port=3306,
        database="express_demo",  # 数据库改为快递库
        charset="utf8mb4"
    )

def query_db(sql, params=None):
    """ 执行SQL，区分查询/增删改操作并返回格式化结果 """
    conn = get_conn()
    cursor = conn.cursor()
    try:
        cursor.execute(sql, params or ())

        if sql.strip().lower().startswith("select"):
            # 查询语句
            rows = cursor.fetchall()
            cols = [desc[0] for desc in cursor.description]
            res = [" | ".join(cols), "-" * 60]
            for row in rows:
                res.append(" | ".join(str(x) for x in row))
            cursor.close()
            conn.close()
            return "\n".join(res)
        else:
            # 增删改事务提交
            conn.commit()
            affected = cursor.rowcount
            cursor.close()
            conn.close()
            if affected > 0:
                return f"操作成功，影响 {affected} 条快递数据"
            elif affected == 0:
                return "操作成功，但没有数据被影响"
            else:
                return "操作成功"
    except Exception as e:
        conn.rollback()
        cursor.close()
        conn.close()
        return f"数据库操作失败：{str(e)}"

# 测试数据库
# if __name__ == '__main__':
#      resutls1 = query_db("select * from express_package")
#      print(resutls1)


# ===================== AI自动生成快递SQL =====================
def gen_sql(prompt):
    print(f"进入SQL生成模块，用户需求：{prompt}")
    client = ZhipuAI()
    # 快递数据表结构提示词
    sys_prompt = """
你是物流快递专用SQL生成器，仅输出纯净SQL语句，不要额外文字。
数据库两张表：
1. express_package（快递包裹表）
字段：package_id(单号), receiver_name(收件人), receiver_email(收件邮箱), address(收货地址), current_site(当前网点), status(物流状态), create_time(入库时间)
2. express_transit（物流时效表）
字段：transit_id, package_id, predict_arrive(预计送达时间), delay_days(滞留天数)

规则：
1. 查询包裹信息关联express_package，查询送达时效关联express_transit
2. 使用receiver_name、package_id作为查询条件
3. 支持SELECT/INSERT/UPDATE/DELETE全操作，兼容MySQL8.0
4. 如需查询某人全部包裹，自动联表查询两张表数据
"""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_db",
                "description": "根据用户自然语言生成快递业务SQL并执行",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": "完整可执行MySQL语句"}
                    },
                    "required": ["sql"]
                }
            }
        }
    ]
    res = client.chat.completions.create(
        model="glm-4",
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt}
        ],
        tools=tools
    )
    msg = res.choices[0].message
    sql = None
    if msg.tool_calls:
        args = json.loads(msg.tool_calls[0].function.arguments)
        sql = args.get("sql")
    else:
        sql = msg.content
    # 清除markdown代码块标记
    sql = sql.replace("```sql", "").replace("```", "").strip()
    return query_db(sql)

# ===================== 智能体工具集（快递业务） =====================
@tool
def package_query(q: str):
    """快递包裹信息查询/新增/修改/删除，传入自然语言需求"""
    print("执行【包裹信息管理工具】")
    return gen_sql(q)

@tool
def transit_query(q: str):
    """物流时效、包裹滞留信息查询，传入自然语言需求"""
    print("执行【物流时效查询工具】")
    return gen_sql(q)

@tool
def bocha_search(query: str):
    """博查联网搜索：查询快递新规、偏远配送政策、滞留处理方案"""
    print("执行【联网搜索工具】")
    url = "https://api.bocha.cn/v1/ai-search"
    headers = {
        "Authorization": f"Bearer {os.getenv('bocha_api_key')}",
        "Content-Type": "application/json"
    }
    data = {"query": query}
    res = requests.post(url=url, headers=headers, json=data)
    return str(res.json())

@tool
def send_email(to: list, subject: str, body: str):
    """给收件人邮箱发送物流通知、取件提醒
    to: 收件邮箱列表，subject: 邮件标题，body: 通知正文
    """
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = "2894886872@qq.com"
    msg["To"] = ", ".join(to)
    # QQ邮箱SSL服务器
    server = smtplib.SMTP_SSL("smtp.qq.com", 465)
    server.login("2894886872@qq.com", "lylopftqwqvqdcig")
    server.sendmail("2894886872@qq.com", to, msg.as_string())
    server.quit()
    print("物流通知邮件发送完成！")
    return "邮件发送成功，已通知客户"

# ===================== 创建快递智能体 =====================
def make_agent():
    llm = ChatOpenAI(
        model="glm-4",
        api_key=os.getenv("zhipuai_api_key"),
        base_url="https://open.bigmodel.cn/api/paas/v4/"
    )
    # 快递业务全部工具
    tools = [bocha_search, send_email, transit_query, package_query]
    memory = InMemorySaver()
    # 快递智能体系统提示词
    system_prompt = """
你是快递网点专用物流AI智能助手，可调用以下工具处理快递业务：
1. package_query：管理包裹（查包裹、新增包裹、修改物流状态、删除旧包裹）
2. transit_query：查询包裹预计送达时间、滞留天数、中转网点时效
3. send_email：给客户邮箱发送物流提醒、滞留通知、取件码
4. bocha_search：联网查询快递行业规则、偏远地区配送政策、包裹滞留处理办法

工具调用规则：
- 用户查包裹、修改包裹信息 → package_query
- 用户问送达时间、包裹滞留 → transit_query
- 用户要求给客户发物流通知 → send_email
- 用户咨询快递行业相关政策、规则 → bocha_search

你拥有对话记忆，能记住上一轮提到的快递单号、收件人，无需用户重复输入。
回答简洁清晰，物流数据用表格形式展示给用户。
"""
    agent = create_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,
        system_prompt=system_prompt
    )
    return agent

# 全局智能体与会话ID
agent = make_agent()
SESSION_ID = "express_001"

# ===================== 前端交互逻辑 =====================
def submit_fn(chatbot, input_txt):
    """用户输入提交，调用智能体"""
    res = agent.invoke(
            {"messages": [("user", input_txt)]},
            config={"configurable": {"thread_id": SESSION_ID}}
        )
    reply = res["messages"][-1].content
    print("======智能体的回复======")
    print(reply)
    print("======智能体的回复======")
    chatbot.append({"role":"user","content":input_txt})
    chatbot.append({"role":"assistant","content":reply})
    return chatbot, ""


def clear_fn():
    """清空对话+重置记忆会话"""
    global SESSION_ID
    SESSION_ID = str(random.random())
    return [], ""

# ===================== Gradio可视化UI界面（物流主题） =====================
with gr.Blocks(title="📦 物流快递智能助手") as demo:
    gr.Markdown("# <center>📦 快递网点 · 物流AI智能助手</center>")
    gr.Markdown("<center>支持包裹查询、时效查看、邮件通知、快递政策检索</center>")
    chatbot = gr.Chatbot(height=600)
    input_txt = gr.Textbox(label="输入指令", placeholder="例：查询张三的快递、把单号20260617包裹发通知给收件人")
    input_txt.submit(fn=submit_fn, inputs=[chatbot, input_txt], outputs=[chatbot, input_txt])
    clear_btn = gr.Button("🗑️清空对话记忆")
    clear_btn.click(fn=clear_fn, outputs=[chatbot, input_txt])

if __name__ == '__main__':
    demo.launch(inbrowser=True)