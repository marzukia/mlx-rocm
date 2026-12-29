#!/usr/bin/env python3
"""R449 battery-reproduction gate correction from the ruling."""


def battery_reproduction_gate(
    battery_median_per_step_ms, r449_steady_median_per_step_ms, battery_own_spread_ms
):
    delta = r449_steady_median_per_step_ms - battery_median_per_step_ms
    return {
        "delta_per_step_ms": delta,
        "battery_own_spread_ms": battery_own_spread_ms,
        "inside_own_spread": abs(delta) <= battery_own_spread_ms,
    }


if __name__ == "__main__":
    result = battery_reproduction_gate(
        13.790949357813862, 13.476345350500196, 6.097575246046592
    )
    assert result["inside_own_spread"] is True
    print(result)
