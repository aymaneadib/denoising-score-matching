"""Row selection for the barrier sweep of Sec. 4.2."""


def sweep_rows(P1, P1_SW, main_setting, shifts):
    """Rows of the barrier sweep: the sweep rows plus the main-setting rows at the sweep's shifts."""
    return P1_SW + [r for r in P1 if r["setting"] == main_setting and r["m"] in shifts]
