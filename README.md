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
