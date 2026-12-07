from app.llm.provider import LLMResult, ToolCall, Usage


def res(text, usage=None):
    return LLMResult(text, [], usage or Usage(10, 5, 0, 0), "end_turn",
                     [{"type": "text", "text": text}])


def tool_res(name, args, call_id="t1"):
    return LLMResult("", [ToolCall(call_id, name, args)], Usage(10, 5, 0, 0), "tool_use",
                     [{"type": "tool_use", "id": call_id, "name": name, "input": args}])
