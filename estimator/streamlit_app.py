from collections.abc import Iterator

import streamlit as st
from pydantic import ValidationError

from app.config import get_settings
from app.services.llm_service import DEFAULT_MAX_TOKENS, build_system_prompt

try:
    get_settings()
except ValidationError as exc:
    st.error(f"Error al cargar la configuración: {exc}")
    st.stop()

st.title("Estimador de proyectos de software")


def stream_estimation(transcription: str) -> Iterator[str]:
    settings = get_settings()
    system_prompt = build_system_prompt()
    model = settings.LLM_MODEL

    if settings.LLM_PROVIDER == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": transcription},
            ],
            max_tokens=DEFAULT_MAX_TOKENS,
            stream=True,
        )
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content is not None:
                yield content
    else:
        from anthropic import Anthropic

        client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        with client.messages.stream(
            model=model,
            max_tokens=DEFAULT_MAX_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": transcription}],
        ) as stream:
            for text in stream.text_stream:
                yield from stream.text_stream


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Pega aquí la transcripción de la reunión")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        # TODO (Paso 4.5): decidir qué excepción capturar y qué hacer si falla.
        for chunk in stream_estimation(prompt):
            full_response += chunk
            placeholder.markdown(full_response + "▍")
        placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
