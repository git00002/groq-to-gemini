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
    GenerateContentRequest   contents, system_instruction, tools
    GroundingMetadata        web_search_queries, grounding_chunks,
                             grounding_supports, search_entry_point
                             (on Candidate, when the google_search
                             tool grounded the response)
    ThinkingConfig           thinking_budget, include_thoughts —
                             include_thoughts=True returns the
                             reasoning as thought parts on the
                             response's Parts (Part.thought)

    grounded_reasoning(resp) pulls a response's thought text out
    together with the searches and sources that ground it.,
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
    function_response — the way a Gemini Part holds one payload.
    A text part with thought=True is a reasoning part: Gemini marks
    the model's thinking this way when thoughts are requested."""
    text: str | None = None
    function_call: FunctionCall | None = None
    function_response: FunctionResponse | None = None
    thought: bool = False

    @classmethod
    def from_text(cls, text: str) -> "Part":
        return cls(text=text)

    @classmethod
    def from_thought(cls, text: str) -> "Part":
        return cls(text=text, thought=True)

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
        out = {"text": self.text if self.text is not None else ""}
        if self.thought:
            out["thought"] = True
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Part":
        if "functionCall" in data:
            return cls(function_call=FunctionCall.from_dict(
                data["functionCall"]))
        if "functionResponse" in data:
            return cls(function_response=FunctionResponse.from_dict(
                data["functionResponse"]))
        return cls(text=data.get("text", ""),
                   thought=bool(data.get("thought", False)))


@dataclass
class Content:
    role: str  # "user" | "model"
    parts: list[Part] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Answer text: non-thought text parts concatenated."""
        return "".join(p.text or "" for p in self.parts if not p.thought)

    @property
    def thought_text(self) -> str:
        """Reasoning text: thought parts concatenated."""
        return "".join(p.text or "" for p in self.parts if p.thought)

    def to_dict(self) -> dict:
        return {"role": self.role,
                "parts": [p.to_dict() for p in self.parts]}

    @classmethod
    def from_dict(cls, data: dict) -> "Content":
        return cls(role=data.get("role", "user"),
                   parts=[Part.from_dict(p)
                          for p in data.get("parts") or []])


@dataclass
class WebChunk:
    """One grounding source: a web page the model searched."""
    uri: str = ""
    title: str = ""

    def to_dict(self) -> dict:
        return {"uri": self.uri, "title": self.title}

    @classmethod
    def from_dict(cls, data: dict) -> "WebChunk":
        return cls(uri=data.get("uri", ""), title=data.get("title", ""))


@dataclass
class GroundingChunk:
    web: WebChunk | None = None

    def to_dict(self) -> dict:
        return {"web": self.web.to_dict()} if self.web else {}

    @classmethod
    def from_dict(cls, data: dict) -> "GroundingChunk":
        web = data.get("web")
        return cls(web=WebChunk.from_dict(web) if web else None)


@dataclass
class Segment:
    """A span of the answer text that grounding supports cite."""
    start_index: int = 0
    end_index: int = 0
    text: str = ""

    def to_dict(self) -> dict:
        return {"startIndex": self.start_index,
                "endIndex": self.end_index, "text": self.text}

    @classmethod
    def from_dict(cls, data: dict) -> "Segment":
        return cls(start_index=data.get("startIndex", 0),
                   end_index=data.get("endIndex", 0),
                   text=data.get("text", ""))


@dataclass
class GroundingSupport:
    """Links one answer segment to the chunks that ground it."""
    segment: Segment = field(default_factory=Segment)
    grounding_chunk_indices: list[int] = field(default_factory=list)
    confidence_scores: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"segment": self.segment.to_dict(),
                "groundingChunkIndices": self.grounding_chunk_indices,
                "confidenceScores": self.confidence_scores}

    @classmethod
    def from_dict(cls, data: dict) -> "GroundingSupport":
        return cls(
            segment=Segment.from_dict(data.get("segment") or {}),
            grounding_chunk_indices=data.get("groundingChunkIndices") or [],
            confidence_scores=data.get("confidenceScores") or [])


@dataclass
class SearchEntryPoint:
    rendered_content: str = ""

    def to_dict(self) -> dict:
        return {"renderedContent": self.rendered_content}

    @classmethod
    def from_dict(cls, data: dict) -> "SearchEntryPoint":
        return cls(rendered_content=data.get("renderedContent", ""))


@dataclass
class GroundingMetadata:
    """How a response was grounded: the searches run, the sources
    found, and which answer segments they support. Present only on
    responses to requests that enabled the google_search tool."""
    web_search_queries: list[str] = field(default_factory=list)
    grounding_chunks: list[GroundingChunk] = field(default_factory=list)
    grounding_supports: list[GroundingSupport] = field(default_factory=list)
    search_entry_point: SearchEntryPoint | None = None

    def to_dict(self) -> dict:
        out = {"webSearchQueries": self.web_search_queries,
               "groundingChunks": [c.to_dict()
                                   for c in self.grounding_chunks],
               "groundingSupports": [s.to_dict()
                                     for s in self.grounding_supports]}
        if self.search_entry_point is not None:
            out["searchEntryPoint"] = self.search_entry_point.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "GroundingMetadata":
        entry = data.get("searchEntryPoint")
        return cls(
            web_search_queries=data.get("webSearchQueries") or [],
            grounding_chunks=[GroundingChunk.from_dict(c)
                              for c in data.get("groundingChunks") or []],
            grounding_supports=[GroundingSupport.from_dict(s)
                                for s in data.get("groundingSupports") or []],
            search_entry_point=(SearchEntryPoint.from_dict(entry)
                                if entry else None),
        )


@dataclass
class Candidate:
    content: Content
    finish_reason: str | None = None
    index: int = 0
    grounding_metadata: GroundingMetadata | None = None

    def to_dict(self) -> dict:
        out = {"content": self.content.to_dict(), "index": self.index}
        if self.finish_reason is not None:
            out["finishReason"] = self.finish_reason
        if self.grounding_metadata is not None:
            out["groundingMetadata"] = self.grounding_metadata.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Candidate":
        grounding = data.get("groundingMetadata")
        return cls(content=Content.from_dict(data.get("content") or {}),
                   finish_reason=data.get("finishReason"),
                   index=data.get("index", 0),
                   grounding_metadata=(GroundingMetadata.from_dict(grounding)
                                       if grounding else None))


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
class ThinkingConfig:
    """Gemini thinking settings. include_thoughts=True makes the
    response carry thought parts — the reasoning itself, which
    grounding then anchors to sources."""
    thinking_budget: int | None = None
    include_thoughts: bool = False

    def to_dict(self) -> dict:
        out: dict = {"includeThoughts": self.include_thoughts}
        if self.thinking_budget is not None:
            out["thinkingBudget"] = self.thinking_budget
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "ThinkingConfig":
        return cls(thinking_budget=data.get("thinkingBudget"),
                   include_thoughts=bool(data.get("includeThoughts", False)))


def google_search_tool() -> dict:
    """The grounding tool entry for a request's tools list. Unlike
    functionDeclarations it has no schema and no local handler —
    Google runs the search; the evidence comes back as the
    candidate's grounding_metadata."""
    return {"googleSearch": {}}


@dataclass
class GenerateContentRequest:
    contents: list[Content] = field(default_factory=list)
    system_instruction: Content | None = None
    tools: list[dict] | None = None  # [{"functionDeclarations": [...]}]
    # Generation settings, kept as a plain dict: Gemini defines no
    # object shape for these, they are wire parameters only.
    generation_config: dict | None = None
    thinking_config: ThinkingConfig | None = None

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
        config = dict(self.generation_config) if self.generation_config \
            else {}
        if self.thinking_config is not None:
            config["thinkingConfig"] = self.thinking_config.to_dict()
        if config:
            out["generationConfig"] = config
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "GenerateContentRequest":
        system = data.get("systemInstruction")
        config = dict(data.get("generationConfig") or {})
        thinking = config.pop("thinkingConfig", None)
        return cls(
            contents=[Content.from_dict(c)
                      for c in data.get("contents") or []],
            system_instruction=(Content.from_dict(system)
                                if system else None),
            tools=data.get("tools"),
            generation_config=config or None,
            thinking_config=(ThinkingConfig.from_dict(thinking)
                             if thinking else None),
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
                        tools: list[dict] | None = None,
                        google_search: bool = False,
                        thinking: ThinkingConfig | None = None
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
    - google_search=True adds the grounding tool; `thinking` sets a
      ThinkingConfig (include_thoughts=True to receive the reasoning
      as thought parts, groundable via the response's metadata).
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

    tool_entries: list[dict] = []
    if tools:
        tool_entries.append({"functionDeclarations": [
            _tool_to_declaration(t) for t in tools]})
    if google_search:
        tool_entries.append(google_search_tool())
    return GenerateContentRequest(
        contents=contents,
        system_instruction=Content(
            role="user",
            parts=[Part.from_text("\n".join(system_texts))],
        ) if system_texts else None,
        tools=tool_entries or None,
        thinking_config=thinking,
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
# Requests, reversed: a Gemini GenerateContentRequest -> a Groq payload
# ---------------------------------------------------------------------------

def request_to_chat_payload(request: GenerateContentRequest,
                            model: str = "openai/gpt-oss-120b") -> dict:
    """Form a Groq chat-completions payload from a Gemini
    GenerateContentRequest object — so a conversation held in
    Gemini's structures can be sent to Groq.

    - system_instruction -> a system message.
    - model contents -> assistant messages; functionCall parts
      become tool_calls, with arguments re-serialized to Groq's
      JSON-string form.
    - functionResponse parts -> tool messages. Gemini matches
      responses to calls by name only, Groq needs a tool_call_id —
      so ids are synthesized (`call_0`, `call_1`, ...) as calls are
      emitted and responses consume them FIFO per name. Two
      same-name calls answered out of order cannot be told apart;
      that ambiguity is Gemini's, inherited here.
    - functionDeclarations -> Groq function tools. The
      google_search tool and thinking config have no Groq
      equivalent and are dropped — a payload sent to Groq is not
      grounded and returns no thought parts.
    - generation_config temperature / maxOutputTokens map to
      temperature / max_tokens.
    """
    messages: list[dict] = []
    if request.system_instruction is not None:
        messages.append({"role": "system",
                         "content": request.system_instruction.text})
    pending: dict[str, list[str]] = {}
    counter = 0
    for content in request.contents:
        text = "".join(
            p.text or "" for p in content.parts
            if p.function_call is None and p.function_response is None
            and not p.thought)
        if content.role == "model":
            message: dict = {"role": "assistant", "content": text or None}
            calls = []
            for part in content.parts:
                if part.function_call is not None:
                    call_id = f"call_{counter}"
                    counter += 1
                    calls.append({
                        "id": call_id, "type": "function",
                        "function": {
                            "name": part.function_call.name,
                            "arguments": json.dumps(part.function_call.args),
                        },
                    })
                    pending.setdefault(
                        part.function_call.name, []).append(call_id)
            if calls:
                message["tool_calls"] = calls
            messages.append(message)
            continue
        responses = [p for p in content.parts
                     if p.function_response is not None]
        if responses:
            for part in responses:
                name = part.function_response.name
                queue = pending.get(name) or []
                if queue:
                    call_id = queue.pop(0)
                else:
                    call_id = f"call_{counter}"
                    counter += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": json.dumps(part.function_response.response),
                })
            if text:
                messages.append({"role": "user", "content": text})
        else:
            messages.append({"role": "user", "content": text})

    payload: dict = {"model": model, "messages": messages}
    declarations = []
    for entry in request.tools or []:
        for declaration in entry.get("functionDeclarations") or []:
            declarations.append({
                "type": "function",
                "function": {
                    "name": declaration.get("name", ""),
                    "description": declaration.get("description", ""),
                    "parameters": declaration.get("parameters")
                    or {"type": "object", "properties": {}},
                },
            })
    if declarations:
        payload["tools"] = declarations
    config = request.generation_config or {}
    if "temperature" in config:
        payload["temperature"] = config["temperature"]
    if "maxOutputTokens" in config:
        payload["max_tokens"] = config["maxOutputTokens"]
    return payload


# ---------------------------------------------------------------------------
# Grounded reasoning: the thought parts, with their evidence attached
# ---------------------------------------------------------------------------

@dataclass
class Source:
    title: str = ""
    uri: str = ""


@dataclass
class GroundedReasoning:
    """A response's reasoning made inspectable: the thought text,
    the answer it produced, the searches that were run, the sources
    they returned, and the supports linking answer segments to
    those sources. Empty grounding fields mean the response was not
    grounded (no google_search tool, or a Groq-side response —
    Groq has no grounding metadata to convert)."""
    reasoning: str = ""
    answer: str = ""
    search_queries: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    supports: list[GroundingSupport] = field(default_factory=list)


def grounded_reasoning(resp: GenerateContentResponse) -> GroundedReasoning:
    """Extract reasoning + evidence from a (possibly grounded)
    GenerateContentResponse object."""
    if not resp.candidates:
        return GroundedReasoning()
    candidate = resp.candidates[0]
    result = GroundedReasoning(
        reasoning=candidate.content.thought_text,
        answer=candidate.content.text,
    )
    metadata = candidate.grounding_metadata
    if metadata is not None:
        result.search_queries = list(metadata.web_search_queries)
        result.sources = [
            Source(title=chunk.web.title, uri=chunk.web.uri)
            for chunk in metadata.grounding_chunks if chunk.web
        ]
        result.supports = list(metadata.grounding_supports)
    return result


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
