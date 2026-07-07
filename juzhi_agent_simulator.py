#!/usr/bin/env python3
"""
聚智智能体平台 × Langfuse 集成 Demo - Agent 模拟器 (聚智大模型网关 HMAC 适配版)
=============================================
模拟聚智平台使用“聚智大模型网关”进行调用，通过 hmac-sha256 进行请求签名，
并通过 langfuse v4 SDK (基于 OpenTelemetry) 将 Trace 数据上报给 Langfuse。

使用方式:
    # 激活虚拟环境
    source .venv/bin/activate
    # 运行模拟器
    python juzhi_agent_simulator_juzhi.py
"""

import time
import os
import base64
import hmac
import hashlib
from datetime import datetime, timezone
from urllib.parse import urlparse
from langfuse import Langfuse, propagate_attributes
from openai import OpenAI

# ========================
# 配置（自动读取同目录下的 .env 配置文件）
# ========================
_dotenv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_dotenv_path):
    with open(_dotenv_path, "r", encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _val = _line.split("=", 1)
                os.environ[_key.strip()] = _val.strip()

LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "http://localhost:10000")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "pk-lf-juzhi-demo")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "sk-lf-juzhi-demo")

# 聚智大模型网关的 HMAC 鉴权配置
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://znt-turing-gateway-proxy.jzznet-service:30013/openapi/flames/api/v1/openai/chat")
JUZHI_API_KEY = os.getenv("JUZHI_API_KEY", "B6A8693729E84B7EA175")
JUZHI_API_SECRET = os.getenv("JUZHI_API_SECRET", "9CF6373DD1484BB6A95A143B7E571C92")
LLM_MODEL = os.getenv("LLM_MODEL", "2c04713c-a4eb-43a1-b977-4afcd856b558")
MODEL_SOURCE = os.getenv("MODEL_SOURCE", "public")

# ========================
# HMAC 签名算法实现
# ========================
def get_signature(host, date, request_line, api_secret):
    signing_str = f"host: {host}\ndate: {date}\n{request_line}"
    digest = hmac.new(
        api_secret.encode('utf-8'),
        signing_str.encode('utf-8'),
        hashlib.sha256
    ).digest()
    return base64.b64encode(digest).decode('utf-8')

def generate_juzhi_auth_key(request_url, api_key, api_secret, model_id, model_source, trace_id):
    http_method = "POST"
    http_request_url = request_url.replace("ws://", "http://").replace("wss://", "https://")
    api_key_key = "hmac api_key"

    parsed_url = urlparse(http_request_url)
    host = parsed_url.hostname

    # 生成 GMT 日期时间戳
    date_str = datetime.now(timezone.utc).strftime('%a, %d %b %Y %H:%M:%S GMT')

    # 构造请求行
    path = parsed_url.path
    request_line = f"{http_method} {path} HTTP/1.1"

    # 生成签名并包装为 Base64 Auth 头部
    signature = get_signature(host, date_str, request_line, api_secret)
    auth_string = (
        f'{api_key_key}=\"{api_key}\", algorithm=\"hmac-sha256\", '
        f'headers=\"host date request-line\", signature=\"{signature}\", '
        f'modelId=\"{model_id}\", modelSource=\"{model_source}\", '
        f'traceId=\"{trace_id}\", host=\"{host}\", '
        f'date=\"{date_str}\", request-line=\"{request_line}\"'
    )
    return base64.b64encode(auth_string.encode('utf-8')).decode('utf-8')

# ========================
# 初始化 Langfuse
# ========================
langfuse = Langfuse(
    base_url=LANGFUSE_HOST,
    public_key=LANGFUSE_PUBLIC_KEY,
    secret_key=LANGFUSE_SECRET_KEY,
)

# ========================
# 模拟测试用例
# ========================
TEST_CASES = [
    {
        "query": "公司的年假制度是怎样的？",
        "context": (
            "根据公司员工手册：入职满1年的员工享有5天年假，满5年10天，满10年15天。"
            "年假需提前3个工作日申请。未休年假可在次年第一季度补休。"
        ),
        "ground_truth": (
            "入职满1年享有5天年假，满5年10天，满10年15天。"
            "需提前3个工作日申请，未休年假可在次年第一季度补休。"
        ),
    },
    {
        "query": "如何申请报销差旅费用？",
        "context": (
            "差旅费报销流程：1.出差前填写出差申请单 2.出差结束后7个工作日内提交报销 "
            "3.需附上发票、行程单等凭证 4.经部门经理审批后财务处理。"
            "单次报销金额超过5000元需总监审批。"
        ),
        "ground_truth": (
            "出差结束后7个工作日内提交报销申请，需附上发票和行程单等凭证，"
            "经部门经理审批后由财务处理。单次超过5000元需总监审批。"
        ),
    },
]

def simulate_agent_run(query: str, context: str, ground_truth: str) -> str:
    metadata = {
        "agent_type": "RAG-QA",
        "platform": "聚智智能体平台-HMAC网关",
        "version": "v2025.02",
        "pipeline": "intent→retrieval→generation→safety",
    }

    with propagate_attributes(
        trace_name="juzhi-agent-conversation",
        tags=["demo", "rag", "hmac-gateway"],
        metadata=metadata,
    ):
        with langfuse.start_as_current_observation(
            name="juzhi-agent-conversation",
            input={"query": query},
        ) as trace:
            trace_id = trace.trace_id

            # ---- Step 1: 意图识别 ----
            with trace.start_as_current_observation(
                name="意图识别",
                input={"query": query},
            ) as intent_span:
                intent_result = "knowledge_qa"
                intent_span.update(output={"intent": intent_result, "confidence": 0.95})

            # ---- Step 2: 知识检索 (RAG) ----
            with trace.start_as_current_observation(
                name="知识检索-RAG",
                input={"query": query},
            ) as retrieval_span:
                retrieval_span.update(output={"retrieved_context": context})

            # ---- Step 3: LLM 生成回答 (带 HMAC 动态加密签名) ----
            system_prompt = f"你是聚智智能客服助手。请基于以下知识库内容回答用户问题。\n知识库内容：\n{context}"
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query},
            ]

            with trace.start_as_current_observation(
                name="llm-answer-generation",
                as_type="generation",
                input=messages,
            ) as generation:
                try:
                    # 动态生成包含时间戳与 HMAC 签名的 Authorization Token 作为 API Key
                    dynamic_api_key = generate_juzhi_auth_key(
                        request_url=LLM_BASE_URL,
                        api_key=JUZHI_API_KEY,
                        api_secret=JUZHI_API_SECRET,
                        model_id=LLM_MODEL,
                        model_source=MODEL_SOURCE,
                        trace_id=trace_id
                    )

                    # 动态构造当前请求的 OpenAI 客户端
                    llm_client = OpenAI(api_key=dynamic_api_key, base_url=LLM_BASE_URL)

                    response = llm_client.chat.completions.create(
                        model=LLM_MODEL,
                        messages=messages,
                        temperature=0.3,
                        max_tokens=512,
                    )
                    answer = response.choices[0].message.content
                    generation.update(
                        output=answer,
                        model=LLM_MODEL,
                        usage_details={
                            "input": response.usage.prompt_tokens,
                            "output": response.usage.completion_tokens,
                        },
                    )
                except Exception as e:
                    answer = f"[Juzhi Gateway LLM 调用失败] {e}"
                    generation.update(
                        output=answer,
                        level="ERROR",
                        status_message=str(e),
                    )

            # ---- Step 4: 安全审核 ----
            with trace.start_as_current_observation(
                name="安全审核",
                input={"answer": answer},
            ) as safety_span:
                safety_span.update(output={"safe": True})

            trace.update(
                output={
                    "answer": answer,
                    "ground_truth": ground_truth,
                }
            )

    print(f"  ✅ Trace 已上报 | trace_id={trace_id}")
    print(f"     Q: {query}")
    print(f"     A: {answer[:80]}{'...' if len(answer) > 80 else ''}")
    return trace_id

def main():
    print("=" * 60)
    print("🚀 聚智平台智能体模拟器 (聚智大模型网关 HMAC 签名版)")
    print("=" * 60)
    print(f"  Langfuse:   {LANGFUSE_HOST}")
    print(f"  网关 URL:   {LLM_BASE_URL}")
    print(f"  评估模型ID: {LLM_MODEL}")
    print(f"  API Key:    {JUZHI_API_KEY}")
    print("=" * 60)
    print()

    trace_ids = []
    for i, case in enumerate(TEST_CASES, 1):
        print(f"--- 测试用例 {i}/{len(TEST_CASES)} ---")
        trace_id = simulate_agent_run(**case)
        trace_ids.append(trace_id)
        if i < len(TEST_CASES):
            time.sleep(1)
        print()

    langfuse.flush()
    langfuse.shutdown()

    print("=" * 60)
    print("🎉 所有测试用例已完成!")
    print(f"   共上报 {len(trace_ids)} 条 Trace")
    print(f"   请访问 Langfuse UI 查看数据: {LANGFUSE_HOST}")
    print("=" * 60)

if __name__ == "__main__":
    main()
