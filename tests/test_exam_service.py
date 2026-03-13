from app.services.exam import decide_next_action


def test_decide_next_action_returns_review_for_low_scores():
    assert decide_next_action(0) == "review"
    assert decide_next_action(4) == "review"


def test_decide_next_action_returns_deepen_for_mid_scores():
    assert decide_next_action(5) == "deepen"
    assert decide_next_action(7) == "deepen"


def test_decide_next_action_returns_advance_for_high_scores():
    assert decide_next_action(8) == "advance"
    assert decide_next_action(10) == "advance"
