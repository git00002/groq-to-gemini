"""Offline tests for groq_to_gemini. Run: python3 test_groq_to_gemini.py

The Gemini side is objects: these tests read attributes
(response.candidates[0].content.parts[0].text), not dict keys,
except at the to_dict()/from_dict() wire boundary.
"""

import json

from groq_to_gemini import (
    ChunkAccumulator,
    GenerateContentRequest,
    GenerateContentResponse,
    ThinkingConfig,
    chat_response_to_generate_content,
    grounded_reasoning,
    messages_to_request,
    request_to_chat_payload,
)

GROUNDED_RESPONSE = {
    "candidates": [{
        "index": 0, "finishReason": "STOP",
        "content": {"role": "model", "parts": [
            {"text": "The toll changed recently, so I check the "
                     "current schedule.", "thought": True},
            {"text": "The current toll is $8."},
        ]},
        "groundingMetadata": {
            "webSearchQueries": ["current bridge toll 2026"],
            "groundingChunks": [
                {"web": {"uri": "https://example.com/tolls",
                         "title": "Toll schedule"}},
            ],
            "groundingSupports": [{
                "segment": {"startIndex": 16, "endIndex": 24,
                            "text": "is $8."},
                "groundingChunkIndices": [0],
                "confidenceScores": [0.91],
            }],
            "searchEntryPoint": {"renderedContent": "<div>search</div>"},
        },
    }],
    "modelVersion": "gemini-2.5-flash",
}

TEXT_RESPONSE = {
    "id": "chatcmpl-1", "model": "openai/gpt-oss-120b", "created": 1,
    "choices": [{
        "index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": "Hello there."},
    }],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3,
              "total_tokens": 15},
}

TOOL_RESPONSE = {
    "id": "chatcmpl-2", "model": "openai/gpt-oss-120b", "created": 2,
    "choices": [{
        "index": 0, "finish_reason": "tool_calls",
        "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "list_files",
                             "arguments": '{"path": "/tmp", "verbose": true}'},
            }],
        },
    }],
    "usage": {"prompt_tokens": 40, "completion_tokens": 9,
              "total_tokens": 49},
}

MESSAGES = [
    {"role": "system", "content": "You are a file assistant."},
    {"role": "user", "content": "List /tmp"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function",
         "function": {"name": "list_files", "arguments": '{"path": "/tmp"}'}},
        {"id": "call_2", "type": "function",
         "function": {"name": "read_file", "arguments": '{"path": "/tmp/a.txt"}'}},
    ]},
    {"role": "tool", "tool_call_id": "call_1", "name": "list_files",
     "content": '["a.txt"]'},
    {"role": "tool", "tool_call_id": "call_2", "name": "read_file",
     "content": "plain text, not json"},
    {"role": "assistant", "content": "Found a.txt."},
]

TOOLS = [{
    "type": "function",
    "function": {
        "name": "list_files", "description": "List files in a directory",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string"}}},
    },
}]

failures = []


def check(label, cond):
    if cond:
        print(f"ok - {label}")
    else:
        failures.append(label)


resp = chat_response_to_generate_content(TEXT_RESPONSE)
check("returns a GenerateContentResponse object",
      isinstance(resp, GenerateContentResponse))
cand = resp.candidates[0]
check("attribute access down the object tree",
      cand.content.role == "model"
      and cand.content.parts[0].text == "Hello there.")
check("response.text shortcut", resp.text == "Hello there.")
check("finish stop -> STOP", cand.finish_reason == "STOP")
check("usage is a UsageMetadata object with counts",
      resp.usage_metadata.prompt_token_count == 12
      and resp.usage_metadata.candidates_token_count == 3
      and resp.usage_metadata.total_token_count == 15)
check("model_version attribute", resp.model_version == "openai/gpt-oss-120b")

as_dict = resp.to_dict()
check("to_dict emits Gemini wire keys",
      as_dict["candidates"][0]["content"]["parts"] == [{"text": "Hello there."}]
      and as_dict["usageMetadata"]["promptTokenCount"] == 12
      and as_dict["modelVersion"] == "openai/gpt-oss-120b")
check("from_dict(to_dict) round-trips to an equal object",
      GenerateContentResponse.from_dict(as_dict) == resp)

resp = chat_response_to_generate_content(TOOL_RESPONSE)
cand = resp.candidates[0]
check("tool_calls finish -> STOP (Gemini has no tool finish)",
      cand.finish_reason == "STOP")
call = cand.content.parts[0].function_call
check("function_call is an object, arguments parsed to an object",
      call.name == "list_files"
      and call.args == {"path": "/tmp", "verbose": True})

length = chat_response_to_generate_content({
    "choices": [{"index": 0, "finish_reason": "length",
                 "message": {"role": "assistant", "content": "cut off"}}],
})
check("length -> MAX_TOKENS",
      length.candidates[0].finish_reason == "MAX_TOKENS")

req = messages_to_request(MESSAGES, TOOLS)
check("system lifted to a system_instruction Content object",
      req.system_instruction.parts[0].text == "You are a file assistant.")
check("system not in contents",
      all(c.text != "You are a file assistant." for c in req.contents))
model_turn = req.contents[1]
check("assistant tool_calls -> function_call Parts, args parsed",
      model_turn.role == "model"
      and model_turn.parts[0].function_call.args == {"path": "/tmp"})
tool_turn = req.contents[2]
check("consecutive tool results merge into one user Content",
      tool_turn.role == "user" and len(tool_turn.parts) == 2)
check("json tool result parsed into function_response.response",
      tool_turn.parts[0].function_response.name == "list_files"
      and tool_turn.parts[0].function_response.response
      == {"result": ["a.txt"]})
check("plain-text tool result wrapped as result",
      tool_turn.parts[1].function_response.response
      == {"result": "plain text, not json"})
check("request to_dict carries functionDeclarations",
      req.to_dict()["tools"][0]["functionDeclarations"][0]["name"]
      == "list_files")
check("request from_dict(to_dict) round-trips to an equal object",
      GenerateContentRequest.from_dict(req.to_dict()) == req)
check("systemInstruction serializes without a role (wire shape)",
      req.to_dict()["systemInstruction"]
      == {"parts": [{"text": "You are a file assistant."}]})
req.generation_config = {"temperature": 0.7, "maxOutputTokens": 1024}
check("generationConfig carried on the request object",
      req.to_dict()["generationConfig"] == {"temperature": 0.7,
                                            "maxOutputTokens": 1024}
      and GenerateContentRequest.from_dict(req.to_dict()) == req)

acc = ChunkAccumulator()
acc.add({"model": "openai/gpt-oss-120b", "choices": [{
    "delta": {"content": "Hel"}, "finish_reason": None}]})
acc.add({"choices": [{"delta": {"content": "lo"}, "finish_reason": None}]})
acc.add({"choices": [{"delta": {"tool_calls": [{
    "index": 0, "id": "call_9",
    "function": {"name": "list_files", "arguments": '{"pa'}}]},
    "finish_reason": None}]})
acc.add({"choices": [{"delta": {"tool_calls": [{
    "index": 0, "function": {"arguments": 'th": "/tmp"}'}}]},
    "finish_reason": "tool_calls"}]})
resp = acc.response()
check("streamed text assembled on the response object",
      resp.text == "Hello")
streamed_call = resp.candidates[0].content.parts[-1].function_call
check("streamed argument fragments assembled and parsed",
      streamed_call.name == "list_files"
      and streamed_call.args == {"path": "/tmp"})

# --- grounding + reasoning ---------------------------------------------
resp = GenerateContentResponse.from_dict(GROUNDED_RESPONSE)
cand = resp.candidates[0]
check("thought part parsed as reasoning, kept out of the answer text",
      cand.content.thought_text.startswith("The toll changed")
      and resp.text == "The current toll is $8.")
meta = cand.grounding_metadata
check("grounding metadata parsed into objects",
      meta.web_search_queries == ["current bridge toll 2026"]
      and meta.grounding_chunks[0].web.title == "Toll schedule"
      and meta.grounding_supports[0].grounding_chunk_indices == [0]
      and meta.search_entry_point.rendered_content == "<div>search</div>")
check("grounded response round-trips to the same wire dict",
      resp.to_dict() == GROUNDED_RESPONSE)

grounded = grounded_reasoning(resp)
check("grounded_reasoning joins reasoning with its evidence",
      grounded.reasoning.startswith("The toll changed")
      and grounded.answer == "The current toll is $8."
      and grounded.sources[0].uri == "https://example.com/tolls"
      and grounded.search_queries == ["current bridge toll 2026"]
      and grounded.supports[0].segment.text == "is $8.")

plain = grounded_reasoning(chat_response_to_generate_content(TEXT_RESPONSE))
check("ungrounded (Groq-side) response yields empty grounding, not a crash",
      plain.sources == [] and plain.search_queries == []
      and plain.answer == "Hello there.")

req = messages_to_request(
    [{"role": "user", "content": "What is the toll?"}],
    google_search=True,
    thinking=ThinkingConfig(include_thoughts=True, thinking_budget=1024))
req_dict = req.to_dict()
check("request can ask for grounding + thoughts",
      req_dict["tools"] == [{"googleSearch": {}}]
      and req_dict["generationConfig"]["thinkingConfig"]
      == {"includeThoughts": True, "thinkingBudget": 1024})
check("request round-trips through from_dict",
      GenerateContentRequest.from_dict(req_dict) == req)

# --- Gemini request -> Groq payload (the reverse direction) -------------
req = messages_to_request(MESSAGES, TOOLS)
payload = request_to_chat_payload(req)
msgs = payload["messages"]
check("gemini request forms a groq payload: system first",
      msgs[0] == {"role": "system",
                  "content": "You are a file assistant."})
check("user content flattens to a string",
      msgs[1] == {"role": "user", "content": "List /tmp"})
assistant = msgs[2]
check("functionCall parts become tool_calls, args back to JSON strings",
      assistant["role"] == "assistant"
      and assistant["tool_calls"][0]["function"]["name"] == "list_files"
      and json.loads(assistant["tool_calls"][0]["function"]
                     ["arguments"]) == {"path": "/tmp"})
check("functionResponses become tool messages matched to synthesized ids",
      msgs[3]["role"] == "tool"
      and msgs[3]["tool_call_id"]
      == assistant["tool_calls"][0]["id"]
      and msgs[4]["tool_call_id"]
      == assistant["tool_calls"][1]["id"])
check("declarations become groq tools",
      payload["tools"][0]["function"]["name"] == "list_files")

grounded_req = messages_to_request(
    [{"role": "user", "content": "What is the toll?"}],
    google_search=True, thinking=ThinkingConfig(include_thoughts=True))
grounded_payload = request_to_chat_payload(grounded_req)
check("google_search/thinking drop out of the groq payload (documented)",
      "tools" not in grounded_payload
      and grounded_payload["messages"]
      == [{"role": "user", "content": "What is the toll?"}])

if failures:
    print("\nFAILURES:")
    for f in failures:
        print(" -", f)
    raise SystemExit(1)
print("\nALL OK")
