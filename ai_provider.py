"""
The one file that talks to an AI provider. Choose the provider in settings.json: "provider" is one
of the names below, and "model" is a model your account can use (for Azure OpenAI, the deployment
name). Run this file on its own to list the choices and see what is set now.

    openai         the OpenAI API                                          key: OPENAI_API_KEY
    azure_openai   Azure OpenAI; set "endpoint" (https://<resource>.openai.azure.com) and,
                   only if your resource needs one, "api_version"           key: AZURE_OPENAI_API_KEY
    gemini         the Google Gemini API, through its OpenAI-compatible endpoint
                                                                            key: GEMINI_API_KEY
    anthropic      the Anthropic API                                       key: ANTHROPIC_API_KEY
    local          a model on your own computer or server with an OpenAI-compatible endpoint
                   (Ollama, LM Studio or vLLM); "endpoint" defaults to Ollama's    no key

Save the key once with api_key.py; a key set in the window is used instead. Every choice except
anthropic goes through the openai library.

The rest of the project never names a provider. It calls json_reply() for one answer in a JSON
schema, or keeps a Conversation for an exchange with tools. Every provider's reply comes back in
the same shape, a Turn, so the checks that follow are the same whichever model answered.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).parent
MESSAGES = "messages"   # the Messages API
CHAT = "chat"           # the Chat Completions API, which OpenAI and the compatible endpoints share


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    library: str                   # the package that talks to it
    keys: tuple[str, ...]          # environment variables that may hold its key; the first one set wins
    style: str                     # MESSAGES or CHAT
    url: str = ""                  # its endpoint, when it isn't the library's default
    needs_endpoint: bool = False   # its address comes from "endpoint" in settings.json
    strict: bool = True            # accepts "strict" on tool and answer schemas
    max_tokens_field: str = "max_tokens"


PROVIDERS = {p.name: p for p in (
    Provider("openai", "OpenAI", "openai", ("OPENAI_API_KEY",), CHAT, max_tokens_field="max_completion_tokens"),
    Provider("azure_openai", "Azure OpenAI", "openai", ("AZURE_OPENAI_API_KEY",), CHAT, needs_endpoint=True,
             max_tokens_field="max_completion_tokens"),
    Provider("gemini", "Google Gemini", "openai", ("GEMINI_API_KEY", "GOOGLE_API_KEY"), CHAT,
             url="https://generativelanguage.googleapis.com/v1beta/openai/", strict=False),
    Provider("anthropic", "Anthropic", "anthropic", ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"), MESSAGES),
    Provider("local", "a local model (Ollama, LM Studio or vLLM)", "openai", (), CHAT,
             url="http://localhost:11434/v1", strict=False),
)}


class ProviderError(Exception):
    """A problem that stops an AI call, explained in plain words."""


@dataclass
class Choice:
    """The provider and model one run uses, from settings.json or the command line."""
    provider: Provider
    model: str
    endpoint: str = ""
    api_version: str = ""
    effort: str = ""            # reasoning effort, for models that take one; blank uses the model's default


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Turn:
    """One reply from the model, in the same shape for every provider."""
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop: str = "done"          # done | tool_calls | max_tokens | refusal
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    request_id: str = ""
    message: object = None      # the reply in the provider's own format, sent back with tool results


# ------------------------------------------------------------------ choosing and connecting

def commands() -> tuple[str, str]:
    """How this project's README writes two commands, for messages: the key helper and pip install."""
    try:
        from api_key import PIP, RUN
    except ImportError:
        return "python api_key.py", "pip install"
    return RUN, PIP


def choose(settings: dict, provider: str | None = None, model: str | None = None,
           effort: str | None = None) -> Choice:
    """The provider and model in settings.json, or the ones given on the command line."""
    name = str(provider or settings.get("provider") or "").strip().lower()
    if not name:
        raise ProviderError('No AI provider is chosen yet. Set "provider" in settings.json to one of: '
                            f'{", ".join(PROVIDERS)}. Run ai_provider.py to see what each needs.')
    if name not in PROVIDERS:
        raise ProviderError(f'"{name}" is not a provider this code supports. Use one of: {", ".join(PROVIDERS)}.')
    chosen = PROVIDERS[name]
    model = str(model or settings.get("model") or "").strip()
    if not model:
        raise ProviderError('No model is set. Put a model your account can use in "model" in settings.json '
                            "(for Azure OpenAI, the deployment name).")
    endpoint = str(settings.get("endpoint") or "").strip()
    if chosen.needs_endpoint and not endpoint:
        raise ProviderError(f'{chosen.label} needs its address: set "endpoint" in settings.json '
                            "(https://<resource>.openai.azure.com).")
    return Choice(chosen, model, endpoint, str(settings.get("api_version") or "").strip(),
                  str(effort if effort is not None else settings.get("effort") or "").strip())


def window_key(p: Provider) -> str | None:
    """A key set in this window, which is used instead of the saved one."""
    return next((os.environ[name] for name in p.keys if os.environ.get(name)), None)


def saved_key(p: Provider) -> str | None:
    try:
        from api_key import saved_key as saved
    except ImportError:
        return None
    return saved(p.name)


def has_key(p: Provider) -> bool:
    return not p.keys or bool(window_key(p) or saved_key(p))


def connect(choice: Choice, timeout: float = 120.0, max_retries: int = 2):
    """The provider's own client, with the key set in this window or the one saved with api_key.py."""
    p = choice.provider
    in_window = window_key(p)
    key = in_window or saved_key(p)
    if p.keys and not key:
        run, _ = commands()
        raise ProviderError(f"No API key for {p.label} was found. Save it once:  {run} save  (see README).")
    return build_client(choice, key, timeout, max_retries, key_in_window=bool(in_window))


def build_client(choice: Choice, key: str | None, timeout: float = 120.0, max_retries: int = 2,
                 key_in_window: bool = False):
    p = choice.provider
    try:
        library = __import__(p.library)
    except ImportError:
        _, pip = commands()
        raise ProviderError(f"The {p.library} library isn't installed. Run:  {pip} {p.library}") from None
    if p.style == MESSAGES:
        # A key or token set in the window is read by the library itself.
        return library.Anthropic(api_key=None if key_in_window else key, timeout=timeout, max_retries=max_retries)
    if p.needs_endpoint and choice.api_version:
        return library.AzureOpenAI(api_key=key, azure_endpoint=choice.endpoint, api_version=choice.api_version,
                                   timeout=timeout, max_retries=max_retries)
    url = choice.endpoint or p.url or None
    if p.needs_endpoint and "/openai/v1" not in url:
        url = url.rstrip("/") + "/openai/v1/"   # Azure OpenAI's v1 route, which needs no api_version
    return library.OpenAI(api_key=key or "none", base_url=url, timeout=timeout, max_retries=max_retries)


def error_names(exc: Exception) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def check_key(name: str, key: str, settings: dict | None = None) -> str:
    """'accepted', 'rejected' or 'not checked'. It lists the models, which uses no tokens."""
    p, settings = PROVIDERS[name], settings or {}
    choice = Choice(p, "", str(settings.get("endpoint") or "").strip(), str(settings.get("api_version") or "").strip())
    if p.needs_endpoint and not choice.endpoint:
        return "not checked"
    try:
        client = build_client(choice, key, timeout=20.0, max_retries=1)
        if p.style == MESSAGES:
            client.models.list(limit=1)
        else:
            client.models.list()
    except Exception as exc:  # no library, no connection or an outage: only a refused key counts as rejected
        names = error_names(exc)
        refused = "AuthenticationError" in names or ("BadRequestError" in names and "api key" in str(exc).lower())
        return "rejected" if refused else "not checked"
    return "accepted"


def explain(exc: Exception, choice: Choice) -> str | None:
    """A plain-words reason for a library error, most specific first; None for anything else."""
    names, p, model = error_names(exc), choice.provider, choice.model
    run, _ = commands()
    if "AuthenticationError" in names:
        return f"{p.label} rejected the API key. Run  {run} check  (see README)."
    if "PermissionDeniedError" in names:
        return f"This API key can't use {model}. Check the key's project and model access."
    if "NotFoundError" in names:
        return f"Model {model} was not found. Check the model name" + (
            " (for Azure OpenAI, the deployment name)." if p.needs_endpoint else ".")
    if "RateLimitError" in names:
        return "The API rate limit was reached. Wait a minute and try again."
    if "BadRequestError" in names:
        return f"The API rejected the request: {getattr(exc, 'message', exc)}"
    if "APIStatusError" in names:
        return f"The API returned error {getattr(exc, 'status_code', '?')}. Try again shortly."
    if "APIConnectionError" in names:
        if not p.keys:
            return f"Couldn't reach the model at {choice.endpoint or p.url}. Check that its server is running."
        return "Couldn't reach the API. Check the internet connection."
    if "CredentialsError" in names or (isinstance(exc, TypeError) and "authentication" in str(exc).lower()):
        return f"No API key was found. Save it once:  {run} save  (see README)."
    if names & {"AnthropicError", "OpenAIError"}:
        return f"{exc} Save the API key first:  {run} save  (see README)."
    return None


# ------------------------------------------------------------------ replies, in one shape

def messages_turn(response, choice: Choice) -> Turn:
    content = list(response.content)   # sent back unchanged with the tool results, thinking blocks included
    calls = [ToolCall(b.id, b.name, b.input if isinstance(b.input, dict) else {})
             for b in content if b.type == "tool_use"]
    stop = {"tool_use": "tool_calls", "refusal": "refusal", "max_tokens": "max_tokens"}.get(response.stop_reason, "done")
    return Turn(text=next((b.text for b in content if b.type == "text"), ""), tool_calls=calls, stop=stop,
                model=response.model or choice.model, input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens, request_id=getattr(response, "_request_id", None) or "",
                message=content)


def chat_message(message, calls: list) -> dict:
    """The model's message as it is sent back: every field it came with, such as a tool call's
    signature, is kept."""
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_unset=True, mode="json")
    sent = {"role": "assistant", "content": message.content}
    if calls:
        sent["tool_calls"] = [{"id": c.id, "type": "function",
                               "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]
    return sent


def chat_turn(response, choice: Choice) -> Turn:
    first = response.choices[0]
    message, finish = first.message, getattr(first, "finish_reason", "") or ""
    raw = getattr(message, "tool_calls", None) or []
    calls = []
    for call in raw:
        try:
            arguments = json.loads(call.function.arguments or "{}")
        except (TypeError, ValueError):
            arguments = {}
        calls.append(ToolCall(call.id, call.function.name, arguments if isinstance(arguments, dict) else {}))
    if getattr(message, "refusal", None) or finish == "content_filter":
        stop = "refusal"
    elif calls or finish == "tool_calls":
        stop = "tool_calls"
    elif finish == "length":
        stop = "max_tokens"
    else:
        stop = "done"
    usage = getattr(response, "usage", None)
    return Turn(text=message.content or "", tool_calls=calls, stop=stop,
                model=getattr(response, "model", "") or choice.model,
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                request_id=getattr(response, "_request_id", None) or "", message=chat_message(message, raw))


class Conversation:
    """An exchange with the chosen model. The messages are kept in the provider's own format, and
    every reply comes back as a Turn.

    tools are given once, provider-neutral: {"name", "description", "parameters": a JSON schema}."""

    def __init__(self, choice: Choice, client, system: str, tools: list[dict] | None = None,
                 schema: dict | None = None, schema_name: str = "answer", max_tokens: int = 4000):
        self.choice, self.client, self.system = choice, client, system
        self.tools, self.schema, self.schema_name, self.max_tokens = tools or [], schema, schema_name, max_tokens
        self.style = choice.provider.style
        self.messages: list = [] if self.style == MESSAGES else [{"role": "system", "content": system}]

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_tool_results(self, turn: Turn, results: list[tuple[ToolCall, str, bool]]) -> None:
        """The model's turn, sent back unchanged, then what each tool returned (True marks a failure)."""
        if self.style == MESSAGES:
            self.messages.append({"role": "assistant", "content": turn.message})
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call.id, "content": text, **({"is_error": True} if failed else {})}
                for call, text, failed in results]})
            return
        self.messages.append(turn.message)
        self.messages += [{"role": "tool", "tool_call_id": call.id, "content": text} for call, text, _ in results]

    def request(self) -> dict:
        """The request for the next reply, in the provider's own format."""
        c, p = self.choice, self.choice.provider
        if self.style == MESSAGES:
            params = {"model": c.model, "max_tokens": self.max_tokens, "system": self.system, "messages": self.messages}
            if self.tools:
                params["tools"] = [{"name": t["name"], "description": t["description"],
                                    "input_schema": t["parameters"], "strict": True} for t in self.tools]
            config = {}
            if c.effort:   # no thinking parameter: thinking is adaptive by default, and effort sets its depth
                config["effort"] = c.effort
            if self.schema:
                config["format"] = {"type": "json_schema", "schema": self.schema}
            if config:
                params["output_config"] = config
            return params
        strict = {"strict": True} if p.strict else {}
        params = {"model": c.model, "messages": self.messages, p.max_tokens_field: self.max_tokens}
        if self.tools:
            params["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                                  "parameters": t["parameters"], **strict}}
                               for t in self.tools]
            if p.strict:
                params["parallel_tool_calls"] = False   # strict schemas hold for one call at a time
        if self.schema:
            params["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": self.schema_name, "schema": self.schema, **strict}}
        if c.effort:
            params["reasoning_effort"] = c.effort
        return params

    def send(self) -> Turn:
        """The model's next reply. A library error comes back as a ProviderError in plain words."""
        params = self.request()
        try:
            if self.style == MESSAGES:
                return messages_turn(self.client.messages.create(**params), self.choice)
            return chat_turn(self.client.chat.completions.create(**params), self.choice)
        except Exception as exc:  # the libraries are imported lazily, so their errors are matched by name
            message = explain(exc, self.choice)
            if message is None:
                raise
            raise ProviderError(message) from exc


def json_reply(choice: Choice, system: str, user: str, schema: dict, name: str = "answer",
               max_tokens: int = 4000, client=None) -> dict:
    """One answer from the model in the given JSON schema, without tools."""
    conversation = Conversation(choice, client or connect(choice), system, schema=schema, schema_name=name,
                                max_tokens=max_tokens)
    conversation.add_user(user)
    turn = conversation.send()
    if turn.stop == "refusal":
        raise ProviderError("The model declined to answer.")
    if turn.stop == "max_tokens":
        raise ProviderError("The answer was cut off before it was complete.")
    try:
        data = json.loads(turn.text)
    except (TypeError, ValueError):
        raise ProviderError("The model's answer was not valid JSON.") from None
    if not isinstance(data, dict):
        raise ProviderError("The model's answer was not a JSON object.")
    return data


# ------------------------------------------------------------------ the list of choices

def main() -> int:
    run, pip = commands()
    print('AI providers this code can use. Choose one in settings.json ("provider"), with a "model" '
          "your account can use.\n")
    for p in PROVIDERS.values():
        if p.needs_endpoint:
            where = ', at the "endpoint" in settings.json'
        elif not p.keys:
            where = f', at {p.url} unless "endpoint" in settings.json says otherwise'
        else:
            where = ""
        key = f"key: {run} save, or {' or '.join(p.keys)} in the window" if p.keys else "no key needed"
        print(f"  {p.name:<13} {p.label}{where}")
        print(f"  {'':<13} library: {pip} {p.library}  ·  {key}")
    path = HERE / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    try:
        choice = choose(settings)
    except ProviderError as exc:
        print(f"\nNow: {exc}")
        return 0
    p = choice.provider
    if not p.keys:
        state = "none needed"
    elif window_key(p):
        state = "set in this window"
    else:
        state = "saved" if saved_key(p) else f"not saved yet ({run} save)"
    print(f"\nNow: {p.name}, model {choice.model}. Key: {state}.")
    try:
        __import__(p.library)
    except ImportError:
        print(f"Its library isn't installed yet:  {pip} {p.library}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")   # the · in the list mustn't stop an older console
    sys.exit(main())
