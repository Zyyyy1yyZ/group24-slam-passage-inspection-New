"""Bounded, state-aware lifecycle bootstrap; never resets an active mapper."""

REVISION = 'bootstrap-v3-gt-readiness'


def requested_transition(state, elapsed_s, stable_s, attempted):
    # Public lifecycle states/transitions: unconfigured=1, inactive=2, active=3;
    # configure=1, activate=3. Leave transitional/unknown/finalized states alone.
    if elapsed_s < 5.0 or stable_s < 1.5:
        return None
    action = {1: 1, 2: 3}.get(state)
    return action if action is not None and action not in attempted else None
