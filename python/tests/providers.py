"""What providers stream, as recorded formats with made-up content, and what they refuse in a request.

Each script takes the number of the response and the tools to call, and gives the events one by one.
"""

import json

ARGS = '{"path": "/tmp/foo"}'
ARG_PARTS = ('{"path": "/tm', 'p/foo"}')


def data(d):
    return f"data: {json.dumps(d)}\n\n"


def event(type, **fields):
    return f"event: {type}\ndata: {json.dumps({'type': type, **fields})}\n\n"


def anthropic(n, tools):
    def block(i, start, *deltas):
        yield event("content_block_start", index=i, content_block=start)
        for d in deltas:
            yield event("content_block_delta", index=i, delta=d)
        yield event("content_block_stop", index=i)

    def text(*parts):
        return [{"type": "text", "text": ""}, *({"type": "text_delta", "text": p} for p in parts)]

    def arguments(*parts):
        return [{"type": "input_json_delta", "partial_json": p} for p in parts]

    message = {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": []}
    usage = {"input_tokens": 10, "output_tokens": 1}
    yield event("message_start", message={**message, "stop_reason": None, "stop_sequence": None, "usage": usage})
    thoughts = [{"type": "thinking_delta", "thinking": t} for t in ("Let me ", "think")]
    signature = {"type": "signature_delta", "signature": f"SIG{n}"}
    yield from block(0, {"type": "thinking", "thinking": "", "signature": ""}, *thoughts, signature)
    yield from block(1, *text("The answer ", "is "))
    if n == 2:  # a tool that the provider runs itself
        search = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
        yield from block(2, search, *arguments('{"query": ', '"x"}'))
        page = {"type": "web_search_result", "url": "http://u", "title": "t", "encrypted_content": "E"}
        found = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{**page, "page_age": None}]}
        yield from block(3, found)
        yield from block(4, *text("42."))
    for i, name in enumerate(tools, 2):
        call = {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": {}}
        yield from block(i, call, *arguments(*ARG_PARTS))
    end = {"stop_reason": "tool_use" if tools else "end_turn", "stop_sequence": None}
    yield event("message_delta", delta=end, usage={"input_tokens": 10, "output_tokens": 9})
    yield event("message_stop")


def responses(encrypted):
    def script(n, tools):
        count = 0

        def e(type, **fields):
            nonlocal count
            count += 1
            return event(type, sequence_number=count, **fields)

        base = {"id": f"resp_{n}", "object": "response", "created_at": 1, "status": "in_progress", "model": "gpt-5"}
        base |= {"output": [], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "error": None}
        base |= {"incomplete_details": None, "instructions": None, "metadata": {}, "temperature": 1, "top_p": 1}
        yield e("response.created", response=base)

        at = {"item_id": f"rs_{n}", "output_index": 0, "summary_index": 0}
        summary = {"type": "summary_text", "text": "Let me think"}
        thought = {"id": f"rs_{n}", "type": "reasoning", "summary": [summary]}
        yield e(
            "response.output_item.added", output_index=0, item={**thought, "summary": [], "encrypted_content": None}
        )
        yield e("response.reasoning_summary_part.added", **at, part={"type": "summary_text", "text": ""})
        for t in ("Let me ", "think"):
            yield e("response.reasoning_summary_text.delta", **at, delta=t)
        if encrypted:
            thought = {**thought, "encrypted_content": f"ENC{n}"}
        yield e("response.output_item.done", output_index=0, item=thought)

        at = {"item_id": f"msg_{n}", "output_index": 1, "content_index": 0}
        text = {"type": "output_text", "text": "The answer is ", "annotations": []}
        said = {"id": f"msg_{n}", "type": "message", "role": "assistant", "status": "completed", "content": [text]}
        yield e("response.output_item.added", output_index=1, item={**said, "status": "in_progress", "content": []})
        yield e("response.content_part.added", **at, part={**text, "text": ""})
        for t in ("The answer ", "is "):
            yield e("response.output_text.delta", **at, delta=t, logprobs=[])
        yield e("response.output_text.done", **at, text="The answer is ", logprobs=[])
        yield e("response.output_item.done", output_index=1, item=said)

        output = [thought, said]
        for i, name in enumerate(tools, 2):
            call = {"id": f"fc_{name}", "type": "function_call", "name": name, "arguments": ARGS}
            call |= {"call_id": f"call_{name}", "status": "completed"}
            at = {"item_id": f"fc_{name}", "output_index": i}
            started = {**call, "arguments": "", "status": "in_progress"}
            yield e("response.output_item.added", output_index=i, item=started)
            for a in ARG_PARTS:
                yield e("response.function_call_arguments.delta", **at, delta=a)
            yield e("response.function_call_arguments.done", **at, arguments=ARGS, name=name)
            yield e("response.output_item.done", output_index=i, item=call)
            output.append(call)
        usage = {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10}
        usage |= {"input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 1}}
        yield e("response.completed", response={**base, "status": "completed", "output": output, "usage": usage})

    return script


def completions(n, tools):
    def chunk(delta, finish=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        base = {"id": f"chatcmpl-{n}", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4.1"}
        return data({**base, "choices": [choice]})

    yield chunk({"role": "assistant", "content": ""})
    for t in ("The answer ", "is "):
        yield chunk({"content": t})
    for i, name in enumerate(tools):
        function = {"name": name, "arguments": ""}
        yield chunk({"tool_calls": [{"index": i, "id": f"call_{name}", "type": "function", "function": function}]})
        for a in ARG_PARTS:
            yield chunk({"tool_calls": [{"index": i, "function": {"arguments": a}}]})
    yield chunk({}, "tool_calls" if tools else "stop")
    yield "data: [DONE]\n\n"


def gemini(n, tools):
    def chunk(part, **more):
        candidate = {"content": {"role": "model", "parts": [part]}, "index": 0, **more}
        usage = {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7}
        return data({"candidates": [candidate], "modelVersion": "g", "responseId": f"r{n}", "usageMetadata": usage})

    for t in ("Let me ", "think"):
        yield chunk({"text": t, "thought": True})
    for t in ("The answer ", "is "):
        yield chunk({"text": t})
    for name in tools:
        yield chunk({"functionCall": {"name": name, "args": json.loads(ARGS)}, "thoughtSignature": "U0lH"})
    yield chunk({"text": ""}, finishReason="STOP")


# What each adapter would send for a conversation. The ones that aren't installed are left out.


def adapters():
    out = {}
    try:
        from langchain_anthropic import ChatAnthropic

        a = ChatAnthropic(model="claude-opus-5-6", api_key="x", max_tokens=100)
        out["anthropic"] = lambda m: a._get_request_payload(m)["messages"]
    except ImportError:
        pass
    try:
        from langchain_openai import ChatOpenAI

        r = ChatOpenAI(model="gpt-5", api_key="x", use_responses_api=True)
        c = ChatOpenAI(model="gpt-4.1", api_key="x", use_responses_api=False)
        out["responses"] = lambda m: r._get_request_payload(m)["input"]
        out["completions"] = lambda m: c._get_request_payload(m)["messages"]
    except ImportError:
        pass
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        g = ChatGoogleGenerativeAI(model="gemini-3-pro-preview", google_api_key="x")
        out["gemini"] = lambda m: [c.model_dump(exclude_none=True) for c in g._prepare_request(m)["contents"]]
    except ImportError:
        pass
    try:
        from langchain_aws.chat_models.bedrock_converse import _messages_to_bedrock

        options = {"model_id": "anthropic.claude-opus-5-6", "provider": "anthropic"}
        out["converse"] = lambda m: _messages_to_bedrock(m, **options)[0]
    except ImportError:
        pass
    try:
        from langchain_mistralai import ChatMistralAI

        mistral = ChatMistralAI(model="mistral-large-latest", api_key="x")
        out["mistral"] = lambda m: mistral._create_message_dicts(m, None)[0]
    except ImportError:
        pass
    try:
        from langchain_groq import ChatGroq

        groq = ChatGroq(model="llama-3.3-70b-versatile", api_key="x")
        out["groq"] = lambda m: groq._create_message_dicts(m, None)[0]
    except ImportError:
        pass
    return out


def faults(kind, request, unfinished=()):
    """What the provider's documented rules forbid. `unfinished`: ids of replies that never ended."""
    sent = json.dumps(request, default=str)
    out = [f"the id of an unfinished reply: {id}" for id in unfinished if f'"{id}"' in sent]
    checks = {"anthropic": _anthropic, "converse": _converse, "responses": _responses, "gemini": _gemini}
    return out + list(checks.get(kind, _completions)(request))


NO_RESULT = "a call without its result right after it"


def _anthropic(messages):
    for i, m in enumerate(messages):
        blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
        for b in blocks:
            if b["type"] == "thinking" and not b.get("signature"):
                yield "thinking without a signature"
            if b["type"] == "text" and not b["text"].strip():
                yield "empty text"
            if "partial_json" in b:
                yield "partial_json"
        after = messages[i + 1]["content"] if i + 1 < len(messages) else []
        calls = [b["id"] for b in blocks if b["type"] == "tool_use"]
        if calls and calls != [b["tool_use_id"] for b in after if isinstance(b, dict) and b["type"] == "tool_result"]:
            yield NO_RESULT
        own = {b["id"] for b in blocks if b["type"] == "server_tool_use"}
        if own - {b.get("tool_use_id") for b in blocks}:
            yield "a call of the provider's own tool without its result"
        if i and m["role"] == messages[i - 1]["role"] == "assistant":
            yield "two assistant turns in a row"


def _converse(messages):
    for i, m in enumerate(messages):
        after = messages[i + 1]["content"] if i + 1 < len(messages) else []
        calls = [b["toolUse"]["toolUseId"] for b in m["content"] if "toolUse" in b]
        if calls and calls != [b["toolResult"]["toolUseId"] for b in after if "toolResult" in b]:
            yield NO_RESULT


def _responses(items):
    calls = [x for x in items if x.get("type") == "function_call"]
    if [c["call_id"] for c in calls] != [x["call_id"] for x in items if x.get("type") == "function_call_output"]:
        yield NO_RESULT
    for c in calls:
        json.loads(c["arguments"])


def _completions(messages):
    waiting = []
    for m in messages:
        if m.get("role") == "tool":
            if not waiting or waiting.pop(0) != m["tool_call_id"]:
                yield "a result out of place"
            continue
        if waiting:
            yield NO_RESULT
        waiting = [c["id"] for c in m.get("tool_calls") or []]
        for c in m.get("tool_calls") or []:
            json.loads(c["function"]["arguments"])


def _gemini(contents):
    for i, c in enumerate(contents):
        after = contents[i + 1]["parts"] if i + 1 < len(contents) else []
        calls = [p["function_call"]["name"] for p in c["parts"] if p.get("function_call")]
        if calls and calls != [p["function_response"]["name"] for p in after if p.get("function_response")]:
            yield NO_RESULT
