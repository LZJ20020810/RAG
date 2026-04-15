import time
from rag import RagService
import config_data as config
import streamlit as st


st.title("智能客服")

st.divider()  # 分隔符

if "message" not in st.session_state:
    st.session_state["message"] = [{"role": "assistant", "content": "欢迎来到智能客服系统，请输入您的问题。"}]

# 确保只创建一次
if "rag" not in st.session_state:
    st.session_state["rag"] = RagService()

for message in st.session_state["message"]:
    st.chat_message(message["role"]).write(message["content"])

prompt = st.chat_input()

if prompt:
    st.chat_message("user").write(prompt)
    st.session_state["message"].append({"role":"user","content":prompt})

    ai_res_list = []
    with st.spinner("AI思考中..."):
        res = st.session_state["rag"].chain.stream({"input":prompt}, config.session_config)


        def capture(generator, cache_list):
            for chunk in generator:
                cache_list.append(chunk)
                yield chunk


        st.chat_message("assistant").write_stream(capture(res,ai_res_list))
        st.session_state["message"].append({"role":"assistant","content":"".join(ai_res_list)})
