from src.graphs.state import get_nth_message


def test_get_nth_message_returns_empty_on_empty_state():
    assert get_nth_message({"messages": []}) == ""


def test_get_nth_message_returns_last_content():
    class Msg:
        content = "hello"

    assert get_nth_message({"messages": [Msg()]}) == "hello"
