"""Second / third class BSP type names produced by core.chanpy_engine._bsp_to_signal."""

SECOND_THIRD_BUY_TYPES = frozenset(
    {
        "second_buy",
        "second_buy_potential",
        "third_buy",
        "third_buy_potential",
    }
)

SECOND_THIRD_SELL_TYPES = frozenset(
    {
        "second_sell",
        "second_sell_potential",
        "third_sell",
        "third_sell_potential",
    }
)

SECOND_THIRD_ALL = SECOND_THIRD_BUY_TYPES | SECOND_THIRD_SELL_TYPES
