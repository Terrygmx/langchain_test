from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


def blog_post(template: str = "", user_input: str = "推荐一本好书：月亮和四便士"):
    if not template:
        template = """
        你是一位专业的技术博客作者，请将用户输入的内容转化为适合在博客发布的长文。
        负责将用户输入内容扩展成140个字左右的文章，并加上合适的表情符号是内容引入入胜并体现专业性
        """

    prompt = ChatPromptTemplate.from_messages([("system", template), ("human", "{text}")])

    model = ChatOllama(model="lfm2.5-thinking:1.2b")

    # 通过LCEL 创建一个Chain，得到一个输出
    chain = prompt | model | StrOutputParser()
    output = chain.invoke({"text": user_input})
    return output

if __name__ == "__main__":
    post = blog_post(user_input="大家十分期待东道主美国的世界杯比赛！")
    print(post)