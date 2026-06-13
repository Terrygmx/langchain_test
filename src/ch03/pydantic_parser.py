from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_ollama import ChatOllama
from langchain_core.exceptions import OutputParserException

# 1. 定义 Pydantic 数据模型
class Author(BaseModel):
    name: str = Field(..., description="The name of the author")
    book_names: List[str] = Field(..., description="list of names of books written by the author")

# 2. 初始化输出解析器
parser = PydanticOutputParser(pydantic_object=Author)

# 3. 构建 Prompt，并使用 partial 注入格式指令
prompt = PromptTemplate(
    template="""你是一个专业的助手。请严格按照以下 JSON 格式要求回答问题。

{format_instructions}

用户问题: {query}

重要提示：
- 只返回纯 JSON 对象
- 不要包含 Markdown 代码块标记（如 
```

```""",
    input_variables=["query"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

input = prompt.format(query="""随机生成一位知名的作家及其代表作品""")
print(input)


# 4. 初始化大模型 - 使用已安装的 Ollama 模型
llm = ChatOllama(model="qwen3.5:4b")  # 使用系统中已安装的模型

# 5. 使用 LCEL 管道语法构建链 (Prompt -> LLM -> Parser)
chain = prompt | llm | parser

# 6. 调用链并获取结构化结果
author_query = "随机生成一位知名的作家及其代表作品"

try:
    result = chain.invoke({"query": author_query})
    print(type(result))
    print(f"作者: {result.name}")
    print(f"代表作: {result.book_names}")
except OutputParserException as e:
    print(f"解析错误: {e}")
    print(f"原始输出内容:\n{e.llm_output}")
    print("\n建议：检查上述输出内容是否符合JSON格式要求")
    
    # 尝试手动解析查看原始响应
    try:
        from langchain_core.runnables import RunnablePassthrough
        
        # 创建一个调试链，只获取LLM的原始输出
        debug_chain = prompt | llm
        raw_response = debug_chain.invoke({"query": author_query})
        print(f"\n=== 调试信息 ===")
        print(f"LLM原始响应类型: {type(raw_response)}")
        print(f"LLM原始响应内容:\n{raw_response.content if hasattr(raw_response, 'content') else raw_response}")
    except Exception as debug_e:
        print(f"调试过程出错: {debug_e}")
