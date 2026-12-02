"""Model adapters accept only the serialized request sent to the provider."""

import json
from dataclasses import asdict, dataclass, field
from time import monotonic


@dataclass
class ModelResult:
    status: str
    response: str | None = None
    elapsed_seconds: float = 0.0
    usage: dict = field(default_factory=dict)
    returned_model: str | None = None
    provider_id: str | None = None
    detail: str | None = None
    provider_status: str | None = None

    def as_record(self):
        return asdict(self)


class OfflineAdapter:
    def dispatch(self, request):
        started = monotonic()
        text = request["input"][0]["content"]
        task = json.loads(text)
        payload = json.dumps(task["offline_example"])
        return ModelResult(
            "completed", payload, monotonic() - started,
            usage={"input_tokens": 0, "output_tokens": 0}, returned_model=request["model"],
        )


def model_request(model, task, *, reasoning_effort, provider, max_output_tokens=None):
    if provider != "offline":
        task = {key: value for key, value in task.items() if key != "offline_example"}
    request = {
        "model": model,
        "reasoning": {"effort": reasoning_effort},
        "input": [{"role": "user", "content": json.dumps(task, ensure_ascii=False)}],
        "store": False,
    }
    if max_output_tokens is not None:
        request["max_output_tokens"] = max_output_tokens
    return request


def corrective_request(original, feedback):
    return {
        **original,
        "input": [
            *original["input"],
            {"role": "user", "content": feedback},
        ],
    }


def prices_for(snapshot, model):
    pricing = snapshot.get("pricing", {})
    return pricing.get("models", {}).get(model)


class OpenAIAdapter:
    def __init__(self, timeout, client=None):
        self.timeout = timeout
        self.client = client

    def dispatch(self, request):
        if self.client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise ValueError("Install game-evals[openai] to use the OpenAI provider") from error
        started = monotonic()
        try:
            if self.client is None:
                self.client = OpenAI(max_retries=0, timeout=self.timeout)
            response = self.client.responses.create(**request)
        except Exception as error:
            # Save status and request IDs, without persisting exception text or headers.
            if not type(error).__module__.startswith("openai"):
                raise
            http = getattr(error, "status_code", None)
            retryable = http in {408, 409, 429} or (http is not None and http >= 500)
            retryable = retryable or type(error).__name__ in {"APITimeoutError", "APIConnectionError"}
            return ModelResult(
                "service_error" if retryable else "provider_error",
                elapsed_seconds=monotonic() - started,
                provider_id=getattr(error, "request_id", None),
                provider_status=str(http) if http is not None else type(error).__name__,
            )
        usage = response.usage.model_dump(mode="json") if response.usage else {}
        status = response.status
        return ModelResult(
            "service_error" if status in {"failed", "cancelled"} else "completed",
            response.output_text,
            monotonic() - started,
            usage=usage,
            returned_model=response.model,
            provider_id=response.id,
            provider_status=status,
        )


def adapter_for(snapshot):
    if snapshot["provider"] == "offline":
        return OfflineAdapter()
    try:
        import openai
    except ImportError as error:
        raise ValueError("Install game-evals[openai] to use the OpenAI provider") from error
    return OpenAIAdapter(snapshot["service"]["timeout_seconds"])


def usage_cost(result, prices):
    return token_cost(result.usage, prices)


def token_cost(usage, prices):
    if prices is None or not isinstance(usage, dict):
        return None
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if any(type(count) is not int or count < 0 for count in (input_tokens, output_tokens)):
        return None
    input_rate = prices["input_per_million"]
    cached_rate = prices.get("cached_input_per_million", input_rate)
    cached = 0
    if cached_rate != input_rate and input_tokens:
        details = usage.get("input_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if type(cached) is not int or not 0 <= cached <= input_tokens:
            return None
    return (
        (input_tokens - cached) * input_rate
        + cached * cached_rate
        + output_tokens * prices["output_per_million"]
    ) / 1_000_000
