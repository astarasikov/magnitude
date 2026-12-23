"""Patch 5, tool results carry their call's name: long OpenCode sessions on Muse Glimmer failed with HTTP 400
"template execution exceeded step limit (2000000)" because the template scans every message per name-less tool
result. Upstream vs patched build on one request of 1500 tool calls and results without `name` (as OpenCode sends):
upstream 400, patched 200."""
from service import agent_request, chat, install, serve


def test_a_long_agent_session_with_name_less_tool_results_is_served():
    with serve(install("BASE")):
        before = chat(agent_request(1500))
    with serve(install("FIX")):
        after = chat(agent_request(1500))
    print(f"upstream: HTTP {before['status']}; patched: HTTP {after['status']}, {after.get('prompt')} prompt tokens")
    assert before["status"] == 400 and "step limit" in before["error"], "upstream refuses the long session"
    assert after["status"] == 200
