"""
LLM 服务 - 大语言模型
参考 LiveTalking/src/llm/llm.py
"""
import os
import logging
import time
from abc import ABC, abstractmethod
from typing import AsyncGenerator, Optional, List, Dict

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


# 默认系统提示词
DEFAULT_SYSTEM_PROMPT = """你是一个友好的数字人助手。请用简洁、自然的语言回答用户的问题。
回答应该适合语音输出，避免使用特殊符号、代码或过长的段落。
保持回答简短有力，通常不超过两三句话。"""


class LLMService(ABC):
    """LLM 服务基类"""

    def __init__(self):
        self.conversation_history: List[Dict[str, str]] = []

    @abstractmethod
    async def generate(self, message: str, stream: bool = True) -> AsyncGenerator[str, None]:
        """
        生成回复

        Args:
            message: 用户消息
            stream: 是否流式输出

        Yields:
            生成的文本片段
        """
        pass

    def reset_history(self):
        """重置对话历史"""
        self.conversation_history.clear()


class OpenAILLM(LLMService):
    """
    OpenAI 兼容的 LLM 服务
    参考 LiveTalking/src/llm/llm.py
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None
    ):
        super().__init__()

        # 从环境变量加载配置
        self.api_key = api_key or os.environ.get("OPEN_AI_API_KEY")
        self.base_url = base_url or os.environ.get("OPEN_AI_URL")
        self.model = model or os.environ.get("LLM_MODEL", "qwen-plus")
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

        if not self.api_key:
            raise RuntimeError("OPEN_AI_API_KEY not set")

        if not self.base_url:
            raise RuntimeError("OPEN_AI_URL not set")

        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

        logger.info(f"OpenAILLM initialized: model={self.model}, base_url={self.base_url}")

    async def generate(self, message: str, stream: bool = True) -> AsyncGenerator[str, None]:
        """
        生成回复

        Args:
            message: 用户消息
            stream: 是否流式输出

        Yields:
            生成的文本片段
        """
        start_time = time.perf_counter()

        # 添加到对话历史
        self.conversation_history.append({"role": "user", "content": message})

        # 构建消息
        messages = [
            {"role": "system", "content": self.system_prompt},
            *self.conversation_history[-10:]  # 保留最近10轮对话
        ]

        try:
            completion = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=stream,
                stream_options={"include_usage": True} if stream else None
            )

            if stream:
                first_chunk = True
                full_response = ""

                async for chunk in completion:
                    if len(chunk.choices) > 0:
                        if first_chunk:
                            first_chunk_time = time.perf_counter()
                            logger.info(f"LLM time to first chunk: {first_chunk_time - start_time:.3f}s")
                            first_chunk = False

                        content = chunk.choices[0].delta.content
                        if content:
                            full_response += content
                            yield content

                # 保存到对话历史
                self.conversation_history.append({"role": "assistant", "content": full_response})

                end_time = time.perf_counter()
                logger.info(f"LLM total time: {end_time - start_time:.3f}s")
            else:
                response = completion.choices[0].message.content
                self.conversation_history.append({"role": "assistant", "content": response})
                yield response

        except Exception as e:
            logger.error(f"LLM error: {e}")
            yield f"抱歉，我遇到了一些问题: {str(e)}"

    async def generate_sentence(self, message: str) -> AsyncGenerator[str, None]:
        """
        生成句子级别的输出
        按标点符号分割，适合 TTS 输入

        Args:
            message: 用户消息

        Yields:
            完整的句子
        """
        buffer = ""
        async for chunk in self.generate(message, stream=True):
            buffer += chunk

            # 检查是否有完整句子
            for i, char in enumerate(buffer):
                if char in ",.!;:，。！？：；":
                    sentence = buffer[:i + 1]
                    buffer = buffer[i + 1:]
                    if len(sentence) > 2:  # 忽略太短的片段
                        yield sentence

        # 输出剩余内容
        if buffer.strip():
            yield buffer


def create_llm(
    llm_type: str = "openai",
    **kwargs
) -> LLMService:
    """
    创建 LLM 服务

    Args:
        llm_type: LLM 类型
        **kwargs: 传递给 LLM 服务的参数

    Returns:
        LLM 服务实例
    """
    if llm_type == "openai":
        return OpenAILLM(**kwargs)
    else:
        raise ValueError(f"Unsupported LLM type: {llm_type}")
