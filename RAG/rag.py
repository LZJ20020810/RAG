from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, RunnableLambda

from vector_stores import VectorStoreService

import config_data as config
import os
from file_history_store import get_history

os.environ["DASHSCOPE_API_KEY"] = ""


def print_prompt(prompt):
    print("="*20)
    print(prompt.to_string())
    return prompt


class RagService(object):
    def __init__(self):
        self.vector_store = VectorStoreService(embedding=DashScopeEmbeddings(model=config.embedding_model_name))

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system","以我提供的已知参考资料为主,简洁和专业地回答用户问题，参考资料：{context}"),
                ("system","并且我提供用户的对话历史记录，如下："),
                MessagesPlaceholder("history"),
                ("user","请回答用户提问：{input}")
            ]
        )

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self.chain =self.__get_chain()


    def __get_chain(self):
        # 检索器
        retriever = self.vector_store.get_retriever()

        def format_document(docs: list[Document]):
            if not docs:
                return "无相关参考资料"

            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段{doc.page_content}\n文档元数据：{doc.metadata}\n\n"

            return formatted_str

        def format_for_prompt(value):
            new_value = {}
            new_value["input"] = value["input"]["input"]
            new_value["context"] = value["context"]
            new_value["history"] = value["input"]["history"]

            return new_value

        def format_for_retriever(value:dict)->str:
            return value["input"]

        chain = (
            {
                "input": RunnablePassthrough(),
                "context":RunnableLambda(format_for_retriever)|  retriever | format_document
            } | RunnableLambda(format_for_prompt) | self.prompt_template | print_prompt | self.chat_model | StrOutputParser()
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
        )

        return conversation_chain





if __name__ == "__main__":
    # session_id配置
    session_config = {
        "configurable":{
            "session_id": "user_001",
        }
    }


    service = RagService()
    res = service.chain.invoke({"input":"我今天穿什么颜色的衣服？"}, session_config)
    print(res)