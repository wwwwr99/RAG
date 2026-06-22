"""
DeepSeek API 客户端（兼容 OpenAI SDK）

使用 openai 库，base_url 指向 DeepSeek API。
"""

from openai import OpenAI


class DeepSeekClient:
    """
    DeepSeek Chat API 封装

    Usage:
        client = DeepSeekClient(api_key="sk-xxx")
        answer = client.chat([{"role": "user", "content": "你好"}])
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
    ):
        if not api_key or api_key == "your-api-key-here":
            raise ValueError(
                "请设置有效的 DeepSeek API Key。\n"
                "获取方式：https://platform.deepseek.com/api_keys\n"
                "配置方式：修改 config.py 中的 DEEPSEEK_API_KEY"
            )

        self.model = model
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> str:
        """
        调用 DeepSeek Chat。

        Args:
            messages: [{"role": "system|user|assistant", "content": "..."}, ...]
            temperature: 生成温度（0=确定性，1=创造性）
            max_tokens: 最大输出 token 数
            stream: 是否流式输出

        Returns:
            模型回复文本
        """
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
        )

        if stream:
            # 流式收集
            chunks = []
            for chunk in response:
                if chunk.choices[0].delta.content:
                    chunks.append(chunk.choices[0].delta.content)
            return "".join(chunks)
        else:
            return response.choices[0].message.content or ""

    def rewrite_query(
        self,
        user_query: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """
        问题优化：将模糊/有歧义的问题重写为清晰独立的检索查询。

        重写策略：
        - 结合历史解析指代词（"它"、"这个" → 具体实体）
        - 补充隐含上下文
        - 保持原意，不做额外推断

        Args:
            user_query: 用户原始问题
            history: 对话历史 [{"role": "user", "content": "..."}, ...]

        Returns:
            优化后的查询字符串（若无需优化则返回原问题）
        """
        history_text = ""
        if history:
            lines = []
            for msg in history[-6:]:  # 只取最近 3 轮
                role = "用户" if msg["role"] == "user" else "助手"
                lines.append(f"{role}：{msg['content']}")
            history_text = "\n".join(lines)

        system_prompt = (
            "你是一个提问优化助手。你的任务是将用户模糊、简短或依赖上下文的问题，"
            "重写为一个独立、清晰、完整的检索查询语句。\n"
            "规则：\n"
            "1. 如果问题已经清晰完整，直接原样返回。\n"
            "2. 如果问题中指代不明（如'它'、'这个'），结合历史解析为具体实体。\n"
            "3. 保持原意，不要添加用户未提及的限定条件。\n"
            "4. 只输出优化后的查询，不要输出任何解释、标点之外的符号。"
        )

        user_content = f"对话历史：\n{history_text}\n\n用户问题：{user_query}\n\n优化后查询：" if history_text else f"用户问题：{user_query}\n\n优化后查询："

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        optimized = self.chat(messages, temperature=0.1, max_tokens=256)
        return optimized.strip() if optimized else user_query

    def generate_answer(
        self,
        user_query: str,
        context_chunks: list[dict],
        max_tokens: int = 2048,
    ) -> str:
        """
        基于检索上下文生成答案。

        Args:
            user_query: 用户问题
            context_chunks: 检索到的 Chunk 列表，每项含 document, metadata
            max_tokens: 最大输出长度

        Returns:
            带来源标注的回答
        """
        # 组装上下文
        context_parts = []
        for i, ch in enumerate(context_chunks, 1):
            source = ch.get("metadata", {}).get("source", "未知来源")
            heading = ch.get("metadata", {}).get("heading_path", "")
            header = f"【来源{i}：{source}，章节：{heading}】" if heading else f"【来源{i}：{source}】"
            context_parts.append(f"{header}\n{ch['document']}")

        context = "\n\n".join(context_parts)

        system_prompt = (
            "你是一个严谨的AI助手。请根据以下上下文回答问题。\n"
            "规则：\n"
            "1. 如果上下文提供了足够信息，请基于上下文回答，并标注引用来源编号（如【来源1】）。\n"
            "2. 如果上下文信息不足，请明确回答'根据现有资料无法确定'，不要编造。\n"
            "3. 如果问题与上下文无关，请说明并尽力回答。\n"
            "4. 回答简洁、结构化，优先使用列表或分点说明。"
        )

        user_content = f"上下文：\n{context}\n\n用户问题：{user_query}\n\n答案（标注引用来源）："

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        return self.chat(messages, temperature=0.3, max_tokens=max_tokens)
