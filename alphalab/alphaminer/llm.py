"""
AlphaMiner LLM 客户端

直接基于 openai SDK 封装，保持简单。
配置复用 alphalab.config（MODEL / BASE_URL / KEY）。
"""
import logging
import os
from typing import List, Optional

# 抑制 openai/httpx 的 HTTP 请求日志，只保留业务日志
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None

from alphalab.config import config as _config


# 默认关闭 glm-5.2 的 thinking 模式，避免首 token 过慢
_NO_THINK = {"thinking": {"type": "disabled"}}
# glm-5.3 强制 enable_thinking=True（关闭 thinking 会 400），
# 按模型自动选择 thinking 参数
_NO_THINK_MODELS = {"glm-5.2", "kimi-k2.6"}


class LLMClient:
    """OpenAI-compatible LLM 客户端"""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.7,
    ):
        self.model = model or _config.MODEL
        self.base_url = base_url or _config.BASE_URL or None
        self.api_key = api_key or _config.KEY or os.getenv("OPENAI_API_KEY")
        self.temperature = temperature

        if OpenAI is None:
            raise ImportError("openai 包未安装，请先安装：pip install openai")

        client_kwargs = {}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        if self.api_key:
            client_kwargs["api_key"] = self.api_key

        self.client = OpenAI(**client_kwargs)

    def chat(
        self,
        messages: List[dict],
        temperature: Optional[float] = None,
        model: Optional[str] = None,
    ) -> str:
        """
        通用 chat completion。

        Args:
            messages: OpenAI 格式 messages
            temperature: 采样温度
            model: 临时覆盖模型

        Returns:
            模型返回的文本内容
        """
        model_name = model or self.model
        # glm-5.2/kimi 支持关 thinking（提速）；glm-5.3 强制 thinking，不传参
        extra = _NO_THINK if model_name in _NO_THINK_MODELS else None
        resp = self.client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature if temperature is not None else self.temperature,
            extra_body=extra,
        )
        return resp.choices[0].message.content or ""

    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
    ) -> str:
        """单轮 completion 快捷接口。"""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, temperature=temperature, model=model)


def chat(messages: List[dict], temperature: float = 0.7, model: Optional[str] = None) -> str:
    """模块级便捷函数：直接传 messages 调用。"""
    return LLMClient(temperature=temperature).chat(messages, model=model)


def complete(prompt: str, system: Optional[str] = None, temperature: float = 0.7, model: Optional[str] = None) -> str:
    """模块级便捷函数：单轮 prompt 调用。"""
    return LLMClient(temperature=temperature).complete(prompt, system=system, model=model)
