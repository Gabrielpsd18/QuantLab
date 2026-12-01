"""Return on the entry notional for linear exposure."""


def gross_return(entry: float, exit_price: float, direction: str) -> float:
    if direction == "largo":
        return (exit_price - entry) / entry
    if direction == "corto":
        return (entry - exit_price) / entry
    raise ValueError("La dirección debe ser largo o corto")


def market_return(entry: float, exit_price: float) -> float:
    """Return on the underlying price, independent of the position direction."""
    return (exit_price - entry) / entry
