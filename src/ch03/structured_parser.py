from typing import List
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama

# 1. 定义 Pydantic 数据模型
class Author(BaseModel):
    name: str = Field(..., description="The name of the author")
    book_names: List[str] = Field(..., description="list of names of books written by the author")

# 2. 初始化大模型
llm = ChatOllama(model="qwen3.5:0.8b")  # 请替换为你实际使用的模型名称

# 3. 绑定结构化输出 Schema
structured_llm = llm.with_structured_output(Author)

# 4. 调用模型并获取结构化结果
author_query = "随机生成一位知名的作家及其代表作品"
result = structured_llm.invoke(author_query)

# 5. 验证结果类型并访问属性
print(type(result))  # 输出: <class '__main__.Author'>
print(f"作者: {result.name}")
print(f"代表作: {result.book_names}")