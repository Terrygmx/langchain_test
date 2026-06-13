from typing import List
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import PydanticOutputParser

class Author(BaseModel):
    name: str = Field(..., description="The name of the author")
    book_names: List[str] = Field(..., description="list of names of books written by the author")

author_query = "随机生成一位知名的作家及其代表作品"

parser = PydanticOutputParser(pydantic_object=Author)





prompt = PromptTemplate(
    template="回答下面的问题：\n{query}\n\n{format_instructions}\n如果是代码块，不要包含首尾的```符号",
    input_variables=["query"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

input_prompt = prompt.format(query=author_query)
print(input_prompt)

model = ChatOllama(model="gpt-oss:20b-cloud")
output = model.invoke(input_prompt)
print(output)

# 解析输出
try:
    parsed_output = parser.parse(output.content)
    print("Parsed Output:")
    print(f"Author: {parsed_output.name}")
    print(f"Books: {parsed_output.book_names}")
except Exception as e:
    print(f"Error parsing output: {e}")
#
# class Author(BaseModel):
#     name: str = Field(..., description="The name of the author")
#     book_names: List[str] = Field(..., description="list of names of books written by the author")
#
# author_query = "随机生成一位知名的作家及其代表作品"
#
# parser = PydanticOutputParser(pydantic_object=Author)
#
# prompt = PromptTemplate(
#     template="回答下面的问题：\n{query}\n\n{format_instructions}\n如果是代码块，不要包含首尾的```符号",
#     input_variables=["query"],
#     partial_variables={"format_instructions": parser.get_format_instructions()},
# )
#
# input = prompt.format(query=author_query)
# print(input)
#
# model = ChatOllama(model="qwen3.5:0.8b")
# output = model.invoke(input)
# print(output)
#
#
# # parser.invoke(output)
