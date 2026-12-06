import json
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from constant import PROVIDERS


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def generation_settings(config):
    source = config["llm_generation"]
    model = source["model_name"]
    settings = {**source, **source.get("model_options", {}).get(model, {})}
    provider = settings.get("provider", settings.get("platform"))
    if provider not in PROVIDERS or not isinstance(model, str) or not model.strip():
        raise ValueError("Select a supported llm_generation.provider and a model_name.")
    result = {"provider": provider, "model_name": model, "max_tokens": settings.get("max_tokens", 8192)}
    for key in ("temperature", "thinking"):
        if settings.get(key) is not None:
            result[key] = settings[key]
    if provider == "openrouter":
        for key in ("routing", "top_p", "top_k", "seed"):
            if settings.get(key) is not None:
                result[key] = settings[key]
    if type(result["max_tokens"]) is not int or result["max_tokens"] <= 0:
        raise ValueError("max_tokens must be a positive integer.")
    return result


class LLM:
    def __init__(self, settings, api_key):
        self.settings = settings
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError(f"Missing local API key for {settings['provider']}.")
        self.api_key = api_key.strip()

    def request_parts(self, prompt):
        s = self.settings
        provider, model = s["provider"], s["model_name"]
        url = PROVIDERS[provider]
        headers = {"Content-Type": "application/json"}
        thinking = s.get("thinking")
        sampling = {"temperature": s["temperature"]} if "temperature" in s else {}
        if provider == "google":
            url += "/" + quote(model, safe="") + ":generateContent"
            headers["x-goog-api-key"] = self.api_key
            options = {"maxOutputTokens": s["max_tokens"], **sampling}
            if thinking is not None:
                if not isinstance(thinking, dict):
                    raise ValueError("Google thinking expects a thinkingConfig mapping (e.g. {thinkingBudget: 0}).")
                options["thinkingConfig"] = thinking
            body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": options}
        else:
            body = {"model": model, "messages": [{"role": "user", "content": prompt}], **sampling}
            body["max_completion_tokens" if provider == "openai" else "max_tokens"] = s["max_tokens"]
            if provider == "anthropic":
                headers.update({"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
                if thinking is not None:
                    if not isinstance(thinking, dict):
                        raise ValueError("Anthropic thinking expects a provider-native mapping.")
                    body["thinking"] = thinking
            else:
                headers["Authorization"] = "Bearer " + self.api_key
                if provider == "openrouter":
                    for key in ("top_p", "top_k", "seed"):
                        if key in s:
                            body[key] = s[key]
                    if "routing" in s:
                        body["provider"] = s["routing"]
                if thinking is not None:
                    if provider == "openrouter":
                        body["reasoning"] = {"enabled": thinking} if isinstance(thinking, bool) else thinking
                        if not isinstance(body["reasoning"], dict):
                            raise ValueError("OpenRouter thinking expects a Boolean or a reasoning mapping.")
                    else:
                        if not isinstance(thinking, str):
                            raise ValueError("OpenAI thinking expects the model's reasoning_effort string.")
                        body["reasoning_effort"] = thinking
        return url, headers, body

    def generate(self, prompt):
        url, headers, body = self.request_parts(prompt)
        request = Request(url, json.dumps(body, allow_nan=False).encode(), headers, method="POST")
        try:
            with build_opener(NoRedirect()).open(request, timeout=180) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"{self.settings['provider']} returned HTTP {exc.code}; check model, options and key.") from exc
        provider = self.settings["provider"]
        if provider == "google":
            candidate = data["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise ValueError("Google did not return a completed response.")
            parts = candidate["content"]["parts"]
            return "\n".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
        if provider == "anthropic":
            if data.get("stop_reason") != "end_turn":
                raise ValueError("Anthropic did not return a completed response.")
            return "\n".join(p["text"] for p in data["content"] if p["type"] == "text")
        choice = data["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError(f"{provider} did not return a completed response.")
        return choice["message"]["content"]
