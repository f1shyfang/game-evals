"""Deterministic reference policy using only a Hanabi seat view."""

from .baseline import card_playability, slot_domain
from .engine import Action, SeatView

BOT_VERSION = "hanabi-reference-bot-v1"


def bot_action(view: SeatView) -> Action:
    """Play safely, give informative hints, discard, or choose a legal fallback.

    Play the leftmost guaranteed playable slot. Prefer the hint that makes the
    most partner slots certainly playable from their literal clues and visible
    fireworks alone. Next discard the slot least likely to be playable. If a
    discard is unavailable, give the first legal hint or play the most likely
    slot. Ties use the supplied, canonical legal-action order.
    """
    actions = view["legal_actions"]
    if not actions:
        raise ValueError("the reference bot requires an active seat view")

    probabilities = card_playability(view)
    for action in actions:
        if action["type"] == "play" and probabilities[action["slot"]] == 1:
            return action.copy()

    hints = [action for action in actions if action["type"] == "hint"]
    if hints:
        playable = {(color, height + 1) for color, height in view["fireworks"].items()}
        partner = view["partner_hand"]
        domains = [slot_domain(slot) for slot in partner]

        def newly_safe(hint: Action) -> int:
            field, value = hint["field"], hint["value"]
            axis = 0 if field == "color" else 1
            count = 0
            for slot, domain in zip(partner, domains, strict=True):
                matches = slot["card"][field] == value
                filtered = {pair for pair in domain if (pair[axis] == value) == matches}
                count += bool(filtered and filtered <= playable and not domain <= playable)
            return count

        hint = max(hints, key=newly_safe)
        if newly_safe(hint):
            return hint.copy()

    discards = [action for action in actions if action["type"] == "discard"]
    if discards:
        return min(discards, key=lambda action: probabilities[action["slot"]]).copy()
    if hints:
        return hints[0].copy()
    return max(actions, key=lambda action: probabilities[action["slot"]]).copy()
