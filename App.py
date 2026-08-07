import streamlit as st
from ollama import chat

st.title("💬 Chat with Rohit's Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("Ask me anything!"):
    # Show user message
    st.chat_message("user").markdown(prompt)

    # Save user message
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    # Get response from Ollama
    response = chat(
        model="llama3.1",
        messages=st.session_state.messages,
    )

    assistant_message = response["message"]["content"]

    # Save assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": assistant_message}
    )

    # Display assistant response
    st.chat_message("assistant").markdown(assistant_message)