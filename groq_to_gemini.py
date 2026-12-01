"""Form Groq responses (OpenAI-shaped) as Google Gemini data
structures — as objects.

Stdlib only. The formats are not universal, and the difference is
not just key names: Groq speaks flat dicts (messages with string
content), while Gemini's structures are *objects* — a
GenerateContentResponse object holding Candidate objects holding a
Content object holding Part objects, attribute access all the way
down (response.candidates[0].content.parts[0].text), the way
Google's own SDKs and protobuf types model them. So the Gemini side
of this library is dataclasses, one class per Gemini structure,
with to_dict()/from_dict() only at the JSON wire boundary.

Structures (one class per Gemini type, per endpoint):

    Part                     text | function_call | function_response
    FunctionCall             name, args (a structured object)
    FunctionResponse         name, response (a structured object)
    Content                  role ("user"|"model"), parts: [Part]
    Candidate                content, finish_reason, index
    UsageMetadata            prompt/candidates/total token counts
    GenerateContentResponse  candidates, usage_metadata, model_version
    GenerateContentRequest   contents, system_instruction, tools,
                             generation_config

Converters:

    chat_response_to_generate_content(resp_dict)
        A Groq chat completion response dict -> a
        GenerateContentResponse object.
    messages_to_request(messages, tools=None)
        Groq/OpenAI messages -> a GenerateContentRequest object,
        so the same conversation can be sent to a Gemini endpoint.
    ChunkAccumulator
        Assemble Groq streaming chunks into a full message, then
        convert. (Gemini delivers functionCall parts whole; Groq
        streams argument fragments, so streaming tool calls must be
        accumulated before they can take Gemini shape.)

Structural differences that bite, handled and documented inline:
  - Groq tool-call `arguments` is a JSON *string*; Gemini
    FunctionCall.args is a structured object. Converted by parsing.
  - Gemini matches function responses to calls by *name* only —
    Groq's `tool_call_id` has no Gemini counterpart. Two simultaneous
    calls to the same tool are unambiguous for Groq, ambiguous for
    Gemini.
  - Groq `finish_reason` "tool_calls" has no Gemini equivalent;
    Gemini function-calling responses end with finishReason "STOP".
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Gemini data structures — objects, as Google models them
# ---------------------------------------------------------------------------

@dataclass
class FunctionCall:
    name: str
    args: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "args": self.args}

    @classmethod
    def from_dict(cls, data: dict) -> "FunctionCall":
        return cls(name=data.get("name", ""), args=data.get("args") or {})


@dataclass
class FunctionResponse:
    name: str
    response: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"name": self.name, "response": self.response}

    @classmethod
    def from_dict(cls, data: dict) -> "FunctionResponse":
        return cls(name=data.get("name", ""),
                   response=data.get("response") or {})


@dataclass
class Part:
    """Exactly one field is set: text, function_call, or
    function_response — the way a Gemini Part holds one payload."""
    text: str | None = None
    function_call: FunctionCall | None = None
    function_response: FunctionResponse | None = None

    @classmethod
    def from_text(cls, text: str) -> "Part":
        return cls(text=text)

    @classmethod
    def from_function_call(cls, name: str, args: dict) -> "Part":
        return cls(function_call=FunctionCall(name, args))

    @classmethod
    def from_function_response(cls, name: str, response: dict) -> "Part":
        return cls(function_response=FunctionResponse(name, response))

    def to_dict(self) -> dict:
        if self.function_call is not None:
            return {"functionCall": self.function_call.to_dict()}
        if self.function_response is not None:
            return {"functionResponse": self.function_response.to_dict()}
        return {"text": self.text if self.text is not None else ""}

    @classmethod
    def from_dict(cls, data: dict) -> "Part":
        if "functionCall" in data:
            return cls(function_call=FunctionCall.from_dict(
                data["functionCall"]))
        if "functionResponse" in data:
            return cls(function_response=FunctionResponse.from_dict(
                data["functionResponse"]))
        return cls(text=data.get("text", ""))


@dataclass
class Content:
    role: str  # "user" | "model"
    parts: list[Part] = field(default_factory=list)

    @property
    def text(self) -> str:
        """All text parts concatenated (the common read)."""
        return "".join(p.text or "" for p in self.parts)

    def to_dict(self) -> dict:
        return {"role": self.role,
                "parts": [p.to_dict() for p in self.parts]}

    @classmethod
    def from_dict(cls, data: dict) -> "Content":
        return cls(role=data.get("role", "user"),
                   parts=[Part.from_dict(p)
                          for p in data.get("parts") or []])


@dataclass
class Candidate:
    content: Content
    finish_reason: str | None = None
    index: int = 0

    def to_dict(self) -> dict:
        out = {"content": self.content.to_dict(), "index": self.index}
        if self.finish_reason is not None:
            out["finishReason"] = self.finish_reason
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Candidate":
        return cls(content=Content.from_dict(data.get("content") or {}),
                   finish_reason=data.get("finishReason"),
                   index=data.get("index", 0))


@dataclass
class UsageMetadata:
    prompt_token_count: int = 0
    candidates_token_count: int = 0
    total_token_count: int = 0

    def to_dict(self) -> dict:
        return {"promptTokenCount": self.prompt_token_count,
                "candidatesTokenCount": self.candidates_token_count,
                "totalTokenCount": self.total_token_count}

    @classmethod
    def from_dict(cls, data: dict) -> "UsageMetadata":
        return cls(prompt_token_count=data.get("promptTokenCount", 0),
                   candidates_token_count=data.get(
                       "candidatesTokenCount", 0),
                   total_token_count=data.get("totalTokenCount", 0))


@dataclass
class GenerateContentResponse:
    candidates: list[Candidate] = field(default_factory=list)
    usage_metadata: UsageMetadata | None = None
    model_version: str | None = None

    @property
    def text(self) -> str:
        """First candidate's text — the shortcut Google's SDKs offer."""
        if not self.candidates:
            return ""
        return self.candidates[0].content.text

    def to_dict(self) -> dict:
        out: dict = {"candidates": [c.to_dict() for c in self.candidates]}
        if self.usage_metadata is not None:
            out["usageMetadata"] = self.usage_metadata.to_dict()
        if self.model_version is not None:
            out["modelVersion"] = self.model_version
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "GenerateContentResponse":
        usage = data.get("usageMetadata")
        return cls(
            candidates=[Candidate.from_dict(c)
                        for c in data.get("candidates") or []],
            usage_metadata=(UsageMetadata.from_dict(usage)
                            if usage else None),
            model_version=data.get("modelVersion"),
        )


@dataclass
class GenerateContentRequest:
    contents: list[Content] = field(default_factory=list)
    system_instruction: Content | None = None
    tools: list[dict] | None = None  # [{"functionDeclarations": [...]}]
    # Generation settings, kept as a plain dict: Gemini defines no
    # object shape for these, they are wire parameters only.
    generation_config: dict | None = None

    def to_dict(self) -> dict:
        out: dict = {"contents": [c.to_dict() for c in self.contents]}
        if self.system_instruction is not None:
            # Gemini's wire shape carries no role on
            # systemInstruction — just parts, as in the documented
            # generateContent examples.
            out["systemInstruction"] = {
                "parts": [p.to_dict()
                          for p in self.system_instruction.parts]}
        if self.tools is not None:
            out["tools"] = self.tools
        if self.generation_config is not None:
            out["generationConfig"] = self.generation_config
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "GenerateContentRequest":
        system = data.get("systemInstruction")
        return cls(
            contents=[Content.from_dict(c)
                      for c in data.get("contents") or []],
            system_instruction=(Content.from_dict(system)
                                if system else None),
            tools=data.get("tools"),
            generation_config=data.get("generationConfig"),
        )


# ---------------------------------------------------------------------------
# Responses: Groq chat completion dict -> GenerateContentResponse object
# ---------------------------------------------------------------------------

_FINISH_REASONS = {
    "stop": "STOP",
    "tool_calls": "STOP",  # Gemini has no tool-calls finish reason
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
}


def _parse_args(arguments) -> dict:
    """Groq sends tool arguments as a JSON string; Gemini's
    FunctionCall.args is an object. Unparseable arguments are
    preserved under `raw_arguments` rather than dropped."""
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except (TypeError, ValueError):
        return {"raw_arguments": arguments}


def _message_to_parts(message: dict) -> list[Part]:
    parts: list[Part] = []
    if message.get("content"):
        parts.append(Part.from_text(message["content"]))
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        parts.append(Part.from_function_call(
            function.get("name", ""), _parse_args(function.get("arguments"))
        ))
    return parts


def chat_response_to_generate_content(resp: dict) -> GenerateContentResponse:
    """Convert one Groq chat completion response dict to a Gemini
    GenerateContentResponse object."""
    candidates = []
    for choice in resp.get("choices") or []:
        message = choice.get("message") or {}
        candidates.append(Candidate(
            content=Content(role="model",
                            parts=_message_to_parts(message)),
            finish_reason=_FINISH_REASONS.get(
                choice.get("finish_reason") or "", "OTHER"),
            index=choice.get("index", 0),
        ))
    usage = resp.get("usage") or {}
    return GenerateContentResponse(
        candidates=candidates,
        usage_metadata=UsageMetadata(
            prompt_token_count=usage.get("prompt_tokens", 0),
            candidates_token_count=usage.get("completion_tokens", 0),
            total_token_count=usage.get("total_tokens", 0),
        ) if usage else None,
        model_version=resp.get("model"),
    )


# ---------------------------------------------------------------------------
# Requests: Groq/OpenAI messages -> GenerateContentRequest object
# ---------------------------------------------------------------------------

def _tool_result_response(content) -> dict:
    """A FunctionResponse.response must be a structured object.
    Tool results arrive as JSON strings (ours) or plain text."""
    if isinstance(content, dict):
        return content
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else {"result": parsed}
    except (TypeError, ValueError):
        return {"result": content}


def messages_to_request(messages: list[dict],
                        tools: list[dict] | None = None
                        ) -> GenerateContentRequest:
    """Convert Groq/OpenAI messages to a Gemini GenerateContentRequest
    object.

    - system messages collect into `system_instruction` (Gemini keeps
      it outside `contents`).
    - assistant -> role "model"; its tool_calls become functionCall
      parts.
    - tool results become functionResponse parts under role "user";
      consecutive tool messages merge into one Content, as Gemini
      expects a turn's responses together.
    """
    contents: list[Content] = []
    system_texts: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            if message.get("content"):
                system_texts.append(message["content"])
            continue
        if role == "tool":
            part = Part.from_function_response(
                message.get("name", ""),
                _tool_result_response(message.get("content")),
            )
            if (contents and contents[-1].role == "user"
                    and contents[-1].parts
                    and contents[-1].parts[0].function_response is not None):
                contents[-1].parts.append(part)
            else:
                contents.append(Content(role="user", parts=[part]))
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append(Content(role=gemini_role,
                                parts=_message_to_parts(message)))

    return GenerateContentRequest(
        contents=contents,
        system_instruction=Content(
            role="user",
            parts=[Part.from_text("\n".join(system_texts))],
        ) if system_texts else None,
        tools=[{"functionDeclarations": [
            _tool_to_declaration(t) for t in tools]}] if tools else None,
    )


def _tool_to_declaration(tool: dict) -> dict:
    """OpenAI function schema -> Gemini functionDeclaration. The
    parameters object passes through (both are JSON-Schema-shaped);
    Gemini ignores keys outside its OpenAPI subset."""
    function = tool.get("function", tool)
    declaration = {"name": function.get("name", ""),
                   "description": function.get("description", "")}
    if function.get("parameters"):
        declaration["parameters"] = function["parameters"]
    return declaration


# ---------------------------------------------------------------------------
# Streaming: accumulate Groq chunks, then convert
# ---------------------------------------------------------------------------

class ChunkAccumulator:
    """Assemble Groq streaming chunks (delta format) into one full
    assistant message, then form it as a GenerateContentResponse
    object with chat_response_to_generate_content()."""

    def __init__(self) -> None:
        self._content: list[str] = []
        self._calls: dict[int, dict] = {}
        self._finish_reason: str | None = None
        self._model: str | None = None
        self._usage: dict | None = None

    def add(self, chunk: dict) -> None:
        self._model = chunk.get("model") or self._model
        if chunk.get("usage"):
            self._usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if choice.get("finish_reason"):
                self._finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                self._content.append(delta["content"])
            for call in delta.get("tool_calls") or []:
                slot = self._calls.setdefault(
                    call.get("index", 0),
                    {"id": call.get("id"), "name": "", "arguments": ""},
                )
                function = call.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["arguments"] += function.get("arguments") or ""

    def response(self) -> GenerateContentResponse:
        message: dict = {"role": "assistant",
                         "content": "".join(self._content) or None}
        if self._calls:
            message["tool_calls"] = [
                {"id": slot["id"], "type": "function",
                 "function": {"name": slot["name"],
                              "arguments": slot["arguments"]}}
                for _i, slot in sorted(self._calls.items())
            ]
        synthetic = {
            "model": self._model,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": self._finish_reason}],
            "usage": self._usage or {},
        }
        return chat_response_to_generate_content(synthetic)
