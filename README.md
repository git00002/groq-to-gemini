# groq-to-gemini

Form Groq responses (OpenAI-shaped) as Google Gemini data
structures. Stdlib only.

The formats are not universal: Groq speaks OpenAI chat completions
(flat dicts, string `content`), Gemini's structures are *objects* —
a `GenerateContentResponse` holding `Candidate`s holding a
`Content` holding `Part`s, attribute access all the way down, the
way Google's own SDKs model them. So the Gemini side of this
library is dataclasses, one class per structure, with
`to_dict()`/`from_dict()` only at the JSON wire boundary.

## What it does

- `chat_response_to_generate_content(resp)` — a Groq chat
  completion response → a Gemini `GenerateContentResponse`:
  candidates with `model`-role content and parts, `finishReason`
  mapping (`stop`/`tool_calls` → `STOP`, `length` → `MAX_TOKENS`,
  `content_filter` → `SAFETY`), and `usageMetadata` token counts.
- `messages_to_request(messages, tools=None)` — Groq/OpenAI
  messages → a Gemini `GenerateContentRequest`: system messages
  lift into `systemInstruction`, tool calls become `functionCall`
  parts, tool results become `functionResponse` parts (consecutive
  results merge into one user `Content`), tool schemas become
  `functionDeclarations`.
- `GenerateContentRequest.generation_config` — optional generation
  settings (temperature, max output tokens), emitted as
  `generationConfig` at the wire boundary. `systemInstruction`
  serializes without a role, matching Gemini's documented wire
  shape.
- `ChunkAccumulator` — assemble Groq streaming chunks into a full
  message, then convert. Gemini delivers `functionCall` parts
  whole; Groq streams argument fragments, so tool calls must be
  accumulated before they can take Gemini shape.

One dataclass per Gemini structure (`Part`, `Content`, `Candidate`,
`UsageMetadata`, `GenerateContentResponse`,
`GenerateContentRequest`), mirroring how Gemini keeps separate
structures per endpoint — read by attribute
(`resp.candidates[0].content.parts[0].text`), with `to_dict()` /
`from_dict()` only at the JSON wire boundary.

## The reverse direction: Gemini structures → Groq

`request_to_chat_payload(request, model=...)` forms a Groq
chat-completions payload from a `GenerateContentRequest` object, so
a conversation held in Gemini's structures can be sent to Groq:
system instruction becomes a system message, `functionCall` parts
become `tool_calls` (arguments re-serialized to JSON strings),
`functionResponse` parts become tool messages, and
`functionDeclarations` become Groq tools.

Two seams show. Gemini matches function responses by name only, so
`tool_call_id`s are synthesized (`call_0`, `call_1`, ...) and
consumed in order per name — same-name calls answered out of order
can't be told apart. And the `google_search` tool and thinking
config have no Groq equivalent: they drop out of the payload, so a
request sent to Groq is ungrounded and returns no thought parts.

## Grounding the reasoning

Gemini can ground a response in Google Search — and with thinking
enabled, the *reasoning* comes back too, anchored to the same
evidence:

- Ask for it on the request: `messages_to_request(msgs,
  google_search=True, thinking=ThinkingConfig(include_thoughts=True))`
  adds the `{"googleSearch": {}}` tool and a `thinkingConfig`.
  Thought parts on the response are marked `Part.thought` and read
  via `Content.thought_text`; `Content.text` stays the answer only.
- The candidate's `grounding_metadata` is a full object tree:
  `web_search_queries`, `grounding_chunks` (sources), and
  `grounding_supports` linking answer segments to the chunks that
  back them, with confidence scores.
- `grounded_reasoning(resp)` extracts it as one `GroundedReasoning`
  object: reasoning, answer, search queries, sources, supports.

Groq has no grounding metadata, so a converted Groq response
yields empty grounding rather than an error — grounding is a
Gemini-side capability.

## Structural differences that bite

- Groq tool-call `arguments` is a JSON *string*; Gemini
  `functionCall.args` is an object. Parsed during conversion;
  unparseable arguments are preserved under `raw_arguments`.
- Gemini matches function responses to calls by *name* only —
  Groq's `tool_call_id` has no counterpart. Two simultaneous calls
  to the same tool are unambiguous for Groq, ambiguous for Gemini.
- Gemini has no `tool_calls` finish reason; function-calling
  responses end with `STOP`.

## Tests

```
python3 test_groq_to_gemini.py   # ALL OK
```
