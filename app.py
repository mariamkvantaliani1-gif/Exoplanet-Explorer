from langchain_core.messages import HumanMessage
from langgraph.types import Command

def chat(graph, text, config):
    result = graph.invoke({'messages': [('user', text)]}, config)
    _print_new_messages(result['messages'])
    return result

def resume_workflow(graph, approve: bool, config):
    result = graph.invoke(Command(resume=approve), config)
    _print_new_messages(result['messages'])
    return result

def _print_new_messages(messages):
    msgs = messages
    try:
        i = max(k for k, m in enumerate(msgs) if isinstance(m, HumanMessage))
        for m in msgs[i:]:
            m.pretty_print()
    except ValueError:
        for m in msgs:
            m.pretty_print()
