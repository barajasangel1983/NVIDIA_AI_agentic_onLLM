from src.prompts.templates import build_context_chat_prompt, build_persona_prompt


def test_persona_prompt_has_required_input_variables():
    prompt = build_persona_prompt()
    assert set(prompt.input_variables) >= {"role", "backstory", "role_options", "directive"}


def test_context_chat_prompt_has_required_input_variables():
    prompt = build_context_chat_prompt()
    assert set(prompt.input_variables) >= {"context"}
