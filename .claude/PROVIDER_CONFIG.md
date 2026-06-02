# Provider Configuration

Each agent declares a `tier` in its frontmatter alongside the Claude Code-specific `model`
field. The `tier` is the provider-agnostic identifier; `model` is the Claude Code alias
(required for the harness to run the agent). Other frameworks should read `tier` and map
it to their own model IDs using the table below.

## Tier → Model mapping

| Tier            | Claude (Anthropic)     | OpenAI          | Google Gemini            |
|-----------------|------------------------|-----------------|--------------------------|
| `standard`      | `claude-sonnet-4-6`    | `gpt-4o-mini`   | `gemini-1.5-flash`       |
| `high-capacity` | `claude-opus-4-8`      | `gpt-4o`        | `gemini-1.5-pro`         |

## Agent tier assignments

| Agent                 | Tier            | Rationale                                              |
|-----------------------|-----------------|--------------------------------------------------------|
| `orchestrator`        | `high-capacity` | Coordinates the whole pipeline; needs strong reasoning |
| `data-quality`        | `standard`      | Structured profiling + gate decision                   |
| `data-cleaning`       | `standard`      | Deterministic transforms + targeted LLM advice         |
| `eda`                 | `standard`      | Pattern recognition and hypothesis generation          |
| `feature-engineering` | `standard`      | Feature review against literature                      |
| `modeling`            | `standard`      | Model selection justification                          |
| `validation`          | `standard`      | Test summarisation                                     |
| `reporting`           | `standard`      | Report generation                                      |
| `research-context`    | `standard`      | Web research and benchmarking                          |
| `dashboard`           | `standard`      | Streamlit scaffold generation                          |

## Using a different provider (Python layer)

The Python agents (`agents/`) accept any object that satisfies the `LLMClient` protocol
(`agents/llm_client.py`):

```python
from agents import OrchestratorAgent
from agents.providers import OpenAIClient

# Swap the whole pipeline to GPT-4o-mini in one line
client = OpenAIClient(model="gpt-4o-mini")
orch = OrchestratorAgent(llm_client=client)
summary = orch.run(project_name="...", file_path="...", target_col="...", task="...")
```

The `llm_client` passed to `OrchestratorAgent` is automatically propagated to every
sub-agent it spawns, so there is only one configuration point.

## Adding a new provider

Implement the `LLMClient` protocol in `agents/providers/`:

```python
# agents/providers/my_provider_client.py
class MyProviderClient:
    def complete(self, prompt: str, system: str | None = None, max_tokens: int = 4096) -> str:
        # call your provider's API
        ...
```

Export it from `agents/providers/__init__.py` and it is ready to use.
