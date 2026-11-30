"""Shared input contract for supervised training and closed-loop navigation."""

ACTIONS = ("MoveAhead", "RotateLeft", "RotateRight", "Done")


def user_prompt(instruction, past_actions, history=4):
    """past_actions contains only earlier actions in the same episode."""
    if history < 0:
        raise ValueError("history must be nonnegative")
    recent = past_actions[-history:] if history else []
    return (
        f"<image>\nGoal: {instruction}\n"
        f"Recent actions (oldest first): {', '.join(recent) or 'none'}\n"
        f"Choose exactly one action: {', '.join(ACTIONS)}. Reply with the action only."
    )
