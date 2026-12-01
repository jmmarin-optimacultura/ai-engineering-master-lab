import time
from collections.abc import Iterator

import anthropic
import openai
import streamlit as st
from pydantic import ValidationError

from app.config import get_settings
from app.context.examples import select_examples
from app.schemas.estimation import EstimationRequest
from app.services.llm_service import DEFAULT_MAX_TOKENS, LLMServiceError, build_system_prompt

try:
    get_settings()
except ValidationError as exc:
    # Show only the field and the message of each error. str(exc) would include
    # input_value, which is the raw configuration and can contain the API keys.
    problems = [
        f"- `{'.'.join(map(str, error['loc'])) or 'configuración'}`: "
        f"{error['msg'].removeprefix('Value error, ')}"
        for error in exc.errors(include_input=False, include_url=False)
    ]
    st.error(
        "La configuración de `.env` no es válida. Corrige lo siguiente y reinicia Streamlit:\n\n"
        + "\n".join(problems)
    )
    st.stop()

st.title("Estimador de proyectos de software")

# Same defaults as the CAG endpoint. Built once so the sidebar shows exactly
# the prompt and examples that are sent to the model.
NUM_EXAMPLES = 3
SYSTEM_PROMPT = build_system_prompt(num_examples=NUM_EXAMPLES)
CAG_EXAMPLES = select_examples(NUM_EXAMPLES)

# Both SDKs default to a 600 s timeout and 2 retries, so a stalled call could keep
# the UI waiting for about 30 minutes. While streaming, the timeout also applies to
# the wait between two chunks. Worst case here: 2 attempts of 60 s.
LLM_TIMEOUT_S = 60.0
LLM_MAX_RETRIES = 1

# Stop reasons that mean the model hit the token limit: "length" (OpenAI)
# and "max_tokens" (Anthropic).
TRUNCATION_REASONS = {"length", "max_tokens"}
TRUNCATED_NOTE = (
    "\n\n⚠️ **Estimación truncada:** el modelo alcanzó el límite de "
    f"{DEFAULT_MAX_TOKENS} tokens y pueden faltar secciones (por ejemplo, los totales)."
)

# The endpoint has no upper bound, so the UI sets its own: about 25k tokens,
# enough for a 1.5-2 hour meeting, and it stops an accidental huge paste.
MAX_TRANSCRIPTION_CHARS = 100_000


def validate_transcription(text: str) -> str | None:
    """Return a message for the user if the text should not be sent, or None if it is valid.

    The minimum length comes from the endpoint's EstimationRequest schema, so the UI
    and the API accept the same transcriptions.
    """
    text = text.strip()
    if len(text) > MAX_TRANSCRIPTION_CHARS:
        return (
            f"La transcripción tiene {len(text):_} caracteres y el máximo es "
            f"{MAX_TRANSCRIPTION_CHARS:_}. Recórtala o divídela antes de enviarla."
        ).replace("_", ".")  # Spanish thousands separator
    try:
        EstimationRequest(transcription=text)
    except ValidationError as exc:
        error = exc.errors()[0]
        if error["type"] == "string_too_short":
            return (
                f"La transcripción es demasiado corta ({len(text)} caracteres). Pega al "
                f"menos {error['ctx']['min_length']} caracteres de la reunión."
            )
        return "La transcripción no es válida."
    return None


def stream_estimation(transcription: str, metrics: dict) -> Iterator[str]:
    """Yield the estimation text chunk by chunk.

    When the stream finishes, `metrics` holds the model and the token usage.
    """
    settings = get_settings()
    model = settings.LLM_MODEL
    metrics.update(provider=settings.LLM_PROVIDER, model=model)

    try:
        if settings.LLM_PROVIDER == "openai":
            client = openai.OpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=LLM_TIMEOUT_S,
                max_retries=LLM_MAX_RETRIES,
            )
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": transcription},
                ],
                max_tokens=DEFAULT_MAX_TOKENS,
                stream=True,
                # Without this, OpenAI does not report token usage when streaming.
                stream_options={"include_usage": True},
            )
            for chunk in stream:
                # The final usage chunk arrives with an empty `choices` list.
                if chunk.usage is not None:
                    metrics["input_tokens"] = chunk.usage.prompt_tokens
                    metrics["output_tokens"] = chunk.usage.completion_tokens
                if not chunk.choices:
                    continue
                metrics["model"] = chunk.model
                if chunk.choices[0].finish_reason is not None:
                    metrics["finish_reason"] = chunk.choices[0].finish_reason
                content = chunk.choices[0].delta.content
                if content is not None:
                    yield content
        else:
            client = anthropic.Anthropic(
                api_key=settings.ANTHROPIC_API_KEY,
                timeout=LLM_TIMEOUT_S,
                max_retries=LLM_MAX_RETRIES,
            )
            with client.messages.stream(
                model=model,
                max_tokens=DEFAULT_MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": transcription}],
            ) as stream:
                yield from stream.text_stream
                final = stream.get_final_message()
            metrics.update(
                model=final.model,
                input_tokens=final.usage.input_tokens,
                output_tokens=final.usage.output_tokens,
                finish_reason=final.stop_reason,
            )

    except (openai.APIError, anthropic.APIError) as exc:
        raise LLMServiceError(f"Error en el servicio LLM: {exc}") from exc


if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Pega aquí la transcripción de la reunión")
input_error = validate_transcription(prompt) if prompt else None
if input_error:
    # Not added to the history and not sent to the model: it costs no tokens.
    st.warning(input_error)
elif prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        metrics: dict = {}
        t0 = time.perf_counter()
        first_token_s = None
        try:
            for chunk in stream_estimation(prompt, metrics):
                if first_token_s is None:
                    first_token_s = time.perf_counter() - t0
                full_response += chunk
                placeholder.markdown(full_response + "▍")
            placeholder.markdown(full_response)
            metrics.update(total_s=time.perf_counter() - t0, first_token_s=first_token_s)
            st.session_state.last_metrics = metrics

            if not full_response:
                st.warning(
                    "El modelo no devolvió texto. Prueba a enviar la transcripción de nuevo."
                )
            elif metrics.get("finish_reason") in TRUNCATION_REASONS:
                # The note goes into the message itself so it stays in the history.
                full_response += TRUNCATED_NOTE
                placeholder.markdown(full_response)
        except LLMServiceError as exc:
            placeholder.markdown(full_response)
            st.error(f"No se pudo completar la estimación: {exc}")
            if full_response:
                full_response += "\n\n⚠️ **Estimación incompleta:** la generación se interrumpió."

    if full_response:
        st.session_state.messages.append({"role": "assistant", "content": full_response})

# The sidebar is drawn at the end of the script so it already shows the metrics
# of the call made in this same run.
with st.sidebar:
    st.header("Contexto CAG")

    st.subheader("Última estimación")
    last = st.session_state.get("last_metrics")
    if last:
        st.caption(f"Proveedor: **{last['provider']}** · Modelo: `{last['model']}`")
        col_in, col_out = st.columns(2)
        col_in.metric("Tokens entrada", last.get("input_tokens", "—"))
        col_out.metric("Tokens salida", last.get("output_tokens", "—"))
        col_total, col_first = st.columns(2)
        col_total.metric("Tiempo total", f"{last['total_s']:.1f} s")
        if last["first_token_s"] is not None:
            col_first.metric("Primer token", f"{last['first_token_s']:.1f} s")
        st.caption(f"Motivo de fin: `{last.get('finish_reason', '—')}`")
    else:
        st.caption("Todavía no hay ninguna estimación completada.")

    with st.expander("System prompt activo"):
        st.code(SYSTEM_PROMPT, language="markdown", wrap_lines=True)

    with st.expander(f"Ejemplos inyectados ({len(CAG_EXAMPLES)})"):
        for example in CAG_EXAMPLES:
            st.markdown(f"#### {example.title}")
            st.markdown(example.estimation_markdown)
            st.divider()
