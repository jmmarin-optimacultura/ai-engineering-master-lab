import time
from collections.abc import Iterator
from dataclasses import dataclass

import structlog

from app.config import get_settings
from app.context.examples import format_examples_for_prompt, select_examples
from app.schemas.estimation import ExampleFormat, PreprocessingMode

log = structlog.get_logger()

DEFAULT_MAX_TOKENS = 4000
EXTRACTION_MAX_TOKENS = 1500


class LLMServiceError(Exception):
    """Raised when the LLM provider call fails."""


# ---------------------------------------------------------------------------
# Prompt building blocks
#
# The two ACTIVE_OUTPUT_PROMPT variants live side by side so the instructor
# can switch between them in the live session (Block 3.4) by editing the
# ACTIVE_OUTPUT_PROMPT assignment below. Uvicorn `--reload` picks up the
# change automatically.
# ---------------------------------------------------------------------------

PROMPT_OUTPUT_BASIC = "Generate an estimation for the project described above."

PROMPT_OUTPUT_STRUCTURED = """\
Generate the estimation with this exact structure:

## Project summary
[2-3 sentences describing the project scope and goals]

## Task breakdown
| Task | Hours | Cost (EUR) |
[one row per task; cost = hours * 62.50 EUR for developer tasks]

## Totals
- Total hours: [number]
- Total cost: [number] EUR
- Recommended team: [composition]
- Estimated duration: [weeks]

## Risks and assumptions
- [3-5 bullet points covering technical risks, scope assumptions, and external dependencies]
"""

# >>> Block 3.4 live switch: change the right-hand side to PROMPT_OUTPUT_STRUCTURED
ACTIVE_OUTPUT_PROMPT = PROMPT_OUTPUT_BASIC


INLINE_CLEANING_BLOCK = """\
The transcription you receive is from a real meeting and may contain:
- Informal small talk you must ignore
- Implicit requirements you must surface explicitly
- Contradictions where you must trust the most recent statement
- Non-technical jargon you must interpret

Extract ONLY the functional and technical requirements relevant to the estimation."""


EXTRACTION_SYSTEM_PROMPT = (
    "You are an analyst. Read the meeting transcription and produce a clean, "
    "deduplicated bullet list of functional requirements, non-functional "
    "requirements, integrations, constraints and explicit deadlines. Ignore "
    "fillers, divagations and off-topic remarks. Output Markdown only."
)


@dataclass
class GenerationOptions:
    """Per-request knobs that drive prompt construction and the LLM call."""

    preprocessing: PreprocessingMode = "none"
    example_format: ExampleFormat = "markdown"
    num_examples: int = 3
    use_examples: bool = True
    model: str | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    thinking_budget: int | None = None


# ---------------------------------------------------------------------------
# System prompt construction
# ---------------------------------------------------------------------------


def build_system_prompt(
    example_format: ExampleFormat = "markdown",
    num_examples: int = 3,
    use_examples: bool = True,
    inline_cleaning: bool = False,
) -> str:
    """Assemble the system prompt with role, rates, output spec and (optionally) examples."""
    role = (
        "You are a senior software consultant with 15+ years of experience in project "
        "estimation. Your task is to produce a detailed software project estimation based "
        "on a meeting transcription provided by the user."
    )
    rates = (
        "Use a developer rate of approximately 62.50 EUR/hour (500 EUR/day) and a designer "
        "rate of approximately 50 EUR/hour (400 EUR/day). Provide realistic, well-justified "
        "numbers."
    )

    examples_block = ""
    if use_examples and num_examples > 0:
        rendered = format_examples_for_prompt(select_examples(num_examples), example_format)
        if rendered:
            examples_block = (
                "Below are reference estimations from previous projects. Use them as a guide "
                "for structure, level of detail, and realistic pricing. Adapt the content to "
                "match the specific project described in the transcription.\n\n"
                + rendered
            )

    cleaning_block = INLINE_CLEANING_BLOCK if inline_cleaning else ""

    sections = [role, cleaning_block, rates, ACTIVE_OUTPUT_PROMPT, examples_block]
    return "\n\n".join(s for s in sections if s)


def system_prompt_for(opts: GenerationOptions) -> str:
    """Return the system prompt for a request with these options.

    Shared by every entry point (endpoint, streaming, UI), so they all send the same prompt.
    """
    return build_system_prompt(
        example_format=opts.example_format,
        num_examples=opts.num_examples,
        use_examples=opts.use_examples,
        inline_cleaning=(opts.preprocessing == "inline_cleaning"),
    )


# ---------------------------------------------------------------------------
# Two-phase preprocessing (phase 1: requirement extraction)
# ---------------------------------------------------------------------------


def extract_requirements(
    transcription: str,
    opts: GenerationOptions,
) -> tuple[str, dict]:
    """Run the cheap phase-1 LLM call that turns a raw transcription into clean requirements.

    Returns (requirements_text, usage_dict) where usage_dict has keys
    'input' and 'output' (token counts) for downstream accounting.
    """
    settings = get_settings()
    model = opts.model or settings.LLM_MODEL

    log.info("extracting_requirements", provider=settings.LLM_PROVIDER, model=model)

    if settings.LLM_PROVIDER == "openai":
        result = _call_openai(
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": transcription},
            ],
            model=model,
            max_tokens=EXTRACTION_MAX_TOKENS,
        )
    else:
        result = _call_anthropic(
            system=EXTRACTION_SYSTEM_PROMPT,
            user_message=transcription,
            model=model,
            max_tokens=EXTRACTION_MAX_TOKENS,
            thinking_budget=None,
        )

    return result["estimation"], {
        "input": result["usage"]["input_tokens"],
        "output": result["usage"]["output_tokens"],
    }


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def generate_estimation(
    transcription: str,
    opts: GenerationOptions | None = None,
) -> dict:
    """Generate a software estimation from a meeting transcription using the configured LLM."""
    opts = opts or GenerationOptions()
    settings = get_settings()

    t0 = time.perf_counter()

    prep_usage = {"input": 0, "output": 0}
    extracted_requirements: str | None = None
    user_input = transcription

    if opts.preprocessing == "two_phase":
        extracted_requirements, prep_usage = extract_requirements(transcription, opts)
        user_input = extracted_requirements

    system_prompt = system_prompt_for(opts)

    model = opts.model or settings.LLM_MODEL

    log.info(
        "generating_estimation",
        provider=settings.LLM_PROVIDER,
        model=model,
        preprocessing=opts.preprocessing,
        example_format=opts.example_format,
        num_examples=opts.num_examples,
        use_examples=opts.use_examples,
        max_tokens=opts.max_tokens,
        thinking_budget=opts.thinking_budget,
    )

    try:
        if settings.LLM_PROVIDER == "openai":
            if opts.thinking_budget is not None:
                log.warning("thinking_budget_ignored_for_provider", provider="openai")
            result = _call_openai(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input},
                ],
                model=model,
                max_tokens=opts.max_tokens,
            )
        else:
            result = _call_anthropic(
                system=system_prompt,
                user_message=user_input,
                model=model,
                max_tokens=opts.max_tokens,
                thinking_budget=opts.thinking_budget,
            )
    except LLMServiceError:
        raise
    except Exception as exc:
        log.error("llm_call_failed", error=str(exc), provider=settings.LLM_PROVIDER)
        raise LLMServiceError(f"LLM call failed: {exc}") from exc

    result["usage"]["preprocessing_input_tokens"] = prep_usage["input"]
    result["usage"]["preprocessing_output_tokens"] = prep_usage["output"]
    result["preprocessing"] = opts.preprocessing
    result["extracted_requirements"] = extracted_requirements
    result["latency_ms"] = int((time.perf_counter() - t0) * 1000)

    return result


# ---------------------------------------------------------------------------
# Streaming entrypoint
# ---------------------------------------------------------------------------

# Both SDKs default to a 600 s timeout and 2 retries, so a stalled call could keep
# the caller waiting for about 30 minutes. While streaming, the timeout also applies
# to the wait between two chunks. Worst case here: 2 attempts of 60 s.
STREAM_TIMEOUT_S = 60.0
STREAM_MAX_RETRIES = 1


def stream_estimation(
    transcription: str,
    opts: GenerationOptions | None = None,
    metrics: dict | None = None,
) -> Iterator[str]:
    """Yield the estimation text chunk by chunk as the LLM generates it.

    Uses the same system prompt as generate_estimation for the same options. When the
    stream ends, `metrics` holds the provider, model, token usage and finish_reason.
    Provider errors are raised as LLMServiceError, also when they happen mid-stream.

    Two-phase preprocessing and extended thinking are not supported while streaming.
    """
    opts = opts or GenerationOptions()
    if opts.preprocessing == "two_phase":
        raise ValueError("stream_estimation does not support preprocessing='two_phase'")
    if opts.thinking_budget is not None:
        raise ValueError("stream_estimation does not support thinking_budget")

    metrics = metrics if metrics is not None else {}
    settings = get_settings()
    model = opts.model or settings.LLM_MODEL
    system_prompt = system_prompt_for(opts)
    metrics.update(provider=settings.LLM_PROVIDER, model=model)

    log.info(
        "streaming_estimation",
        provider=settings.LLM_PROVIDER,
        model=model,
        preprocessing=opts.preprocessing,
        max_tokens=opts.max_tokens,
    )

    if settings.LLM_PROVIDER == "openai":
        yield from _stream_openai(system_prompt, transcription, model, opts.max_tokens, metrics)
    else:
        yield from _stream_anthropic(system_prompt, transcription, model, opts.max_tokens, metrics)

    log.info("llm_stream_finished", **metrics)


# ---------------------------------------------------------------------------
# Provider wrappers
# ---------------------------------------------------------------------------


def _stream_openai(
    system: str, user_message: str, model: str, max_tokens: int, metrics: dict
) -> Iterator[str]:
    """Stream a chat completion from OpenAI, filling `metrics` as chunks arrive."""
    import openai

    settings = get_settings()
    client = openai.OpenAI(
        api_key=settings.OPENAI_API_KEY,
        timeout=STREAM_TIMEOUT_S,
        max_retries=STREAM_MAX_RETRIES,
    )
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            max_tokens=max_tokens,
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
    except openai.APIError as exc:
        log.error("llm_stream_failed", provider="openai", error=str(exc))
        raise LLMServiceError(f"Error en el servicio LLM: {exc}") from exc


def _stream_anthropic(
    system: str, user_message: str, model: str, max_tokens: int, metrics: dict
) -> Iterator[str]:
    """Stream a message from Anthropic, filling `metrics` when the stream ends."""
    import anthropic
    import httpx2

    settings = get_settings()
    client = anthropic.Anthropic(
        api_key=settings.ANTHROPIC_API_KEY,
        timeout=STREAM_TIMEOUT_S,
        max_retries=STREAM_MAX_RETRIES,
    )
    try:
        with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        ) as stream:
            yield from stream.text_stream
            final = stream.get_final_message()
    except anthropic.APIError as exc:
        log.error("llm_stream_failed", provider="anthropic", error=str(exc))
        raise LLMServiceError(f"Error en el servicio LLM: {exc}") from exc
    # Unlike the OpenAI SDK, the Anthropic SDK does not wrap transport errors raised
    # while reading the stream: a dropped connection or a read timeout mid-stream
    # escapes as a raw httpx2 exception instead of an APIError.
    except httpx2.TimeoutException as exc:
        log.error("llm_stream_failed", provider="anthropic", error=repr(exc))
        raise LLMServiceError(
            f"Error en el servicio LLM: el proveedor dejó de responder durante más de "
            f"{STREAM_TIMEOUT_S:.0f} s"
        ) from exc
    except httpx2.RequestError as exc:
        log.error("llm_stream_failed", provider="anthropic", error=repr(exc))
        raise LLMServiceError(
            "Error en el servicio LLM: se perdió la conexión con el proveedor"
        ) from exc
    metrics.update(
        model=final.model,
        input_tokens=final.usage.input_tokens,
        output_tokens=final.usage.output_tokens,
        finish_reason=final.stop_reason,
    )


def _call_openai(messages: list[dict], model: str, max_tokens: int) -> dict:
    """Send a chat completion request to the OpenAI API."""
    from openai import OpenAI

    settings = get_settings()
    client = OpenAI(api_key=settings.OPENAI_API_KEY)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
    )

    usage = response.usage
    finish_reason = response.choices[0].finish_reason or "stop"

    log.info(
        "llm_response_received",
        provider="openai",
        model=response.model,
        finish_reason=finish_reason,
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
    )

    return {
        "estimation": response.choices[0].message.content,
        "model": response.model,
        "provider": "openai",
        "finish_reason": finish_reason,
        "usage": {
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        },
    }


def _call_anthropic(
    system: str,
    user_message: str,
    model: str,
    max_tokens: int,
    thinking_budget: int | None,
) -> dict:
    """Send a message request to the Anthropic API."""
    from anthropic import Anthropic

    settings = get_settings()
    client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)

    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user_message}],
    }
    if thinking_budget is not None:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        # Anthropic requires max_tokens > thinking_budget; pad with headroom for the answer.
        kwargs["max_tokens"] = max(max_tokens, thinking_budget + 1024)

    response = client.messages.create(**kwargs)

    finish_reason = response.stop_reason or "stop"

    # When extended thinking is enabled the response contains thinking blocks
    # before the final text block. Pick the first text block.
    estimation_text = next(
        (block.text for block in response.content if getattr(block, "type", None) == "text"),
        "",
    )

    log.info(
        "llm_response_received",
        provider="anthropic",
        model=response.model,
        finish_reason=finish_reason,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )

    return {
        "estimation": estimation_text,
        "model": response.model,
        "provider": "anthropic",
        "finish_reason": finish_reason,
        "usage": {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        },
    }
