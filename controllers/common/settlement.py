def terminal_settlement(bess, soc, buy_price, sell_price):
    """Settle missing energy as an import and surplus as an export at the closing tariffs."""
    deficit = (bess["soc_init_frac"] - soc) * bess["e_cap_kwh"]
    return max(deficit, 0.0) / bess["eta_charge"] * buy_price + min(deficit, 0.0) * bess["eta_discharge"] * sell_price
