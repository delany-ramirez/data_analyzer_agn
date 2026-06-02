import json
from typing import Any

import pandas as pd

_DEFAULT_MODEL = "claude-sonnet-4-6"
_default_client: Any = None


def _get_client(llm_client: Any = None) -> Any:
    """Return the provided client, or lazily create a default Anthropic one."""
    if llm_client is not None:
        return llm_client
    global _default_client
    if _default_client is None:
        import anthropic
        _ac = anthropic.Anthropic()
        _model = _DEFAULT_MODEL

        class _AnthropicWrapper:
            def complete(self, prompt: str, system: str | None = None, max_tokens: int = 4096) -> str:
                kwargs: dict = {
                    "model": _model,
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if system:
                    kwargs["system"] = system
                return _ac.messages.create(**kwargs).content[0].text

        _default_client = _AnthropicWrapper()
    return _default_client


def interpret_eda_results(
    profile: dict,
    business_context: str,
    llm_client: Any = None,
) -> str:
    """Generate a business-language interpretation of a data profile."""
    client = _get_client(llm_client)
    prompt = (
        f"You are a senior data analyst. Interpret this dataset profile in business terms.\n"
        f"Context: {business_context}\n\n"
        f"Dataset profile:\n{json.dumps(profile, indent=2, default=str)[:3000]}\n\n"
        "Provide:\n"
        "1. The 3 most critical quality issues and their business impact\n"
        "2. The most relevant patterns found\n"
        "3. Specific, prioritised recommendations\n\n"
        "Respond concisely and action-oriented."
    )
    return client.complete(prompt, max_tokens=1000)


def classify_text_column(
    df: pd.DataFrame,
    text_col: str,
    categories: list[str],
    sample_size: int = 200,
    llm_client: Any = None,
) -> pd.DataFrame:
    """Classify free-text values into provided categories using an LLM."""
    client = _get_client(llm_client)
    sample = df[text_col].dropna().head(sample_size).tolist()
    cat_str = ", ".join(categories)
    prompt = (
        f"Classify each text into EXACTLY ONE of: {cat_str}\n\n"
        f"Texts:\n{json.dumps(sample)}\n\n"
        "Reply with ONLY a JSON array of strings (one category per text, same order). "
        "No explanations."
    )
    response = client.complete(prompt, max_tokens=1000)
    try:
        classifications = json.loads(response)
        df_out = df.head(sample_size).copy()
        df_out[f"{text_col}_category"] = classifications
        return df_out
    except json.JSONDecodeError:
        print("LLM response was not valid JSON")
        return df


def generate_insight_narrative(
    findings: list[str],
    audience: str = "technical",
    language: str = "English",
    llm_client: Any = None,
) -> str:
    """Turn a list of findings into a cohesive narrative paragraph."""
    client = _get_client(llm_client)
    prompt = (
        f"Turn these data findings into a clear, cohesive paragraph for a {audience} audience.\n"
        f"Language: {language}\n\n"
        "Findings:\n" + "\n".join(f"- {f}" for f in findings) + "\n\n"
        "Write 2-3 sentences max. Be specific with numbers."
    )
    return client.complete(prompt, max_tokens=500)
