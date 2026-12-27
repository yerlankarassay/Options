from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class Leg:
    kind: str            # "call", "put" or "stock"
    qty: float           # +1 = buy one, -1 = sell one
    premium: float       # price per unit (for stock: the purchase price)
    strike: float = 0.0


def leg_pnl(leg, S):
    """P&L of one leg at expiry, for each possible index level in S."""
    if leg.kind == "call":
        payoff = np.maximum(S - leg.strike, 0)
    elif leg.kind == "put":
        payoff = np.maximum(leg.strike - S, 0)
    else:
        payoff = S
    return leg.qty * (payoff - leg.premium)


def position_pnl(legs, S):
    """Total P&L: just add up the legs."""
    return sum(leg_pnl(leg, S) for leg in legs)


def show(legs, S, title=""):
    """Plot each leg (dashed) and the total (solid), and print the key numbers."""
    total = position_pnl(legs, S)
    cost = sum(leg.qty * leg.premium for leg in legs)
    cross = np.where(np.sign(total[:-1]) != np.sign(total[1:]))[0]
    print(f"Cost today: {cost:.1f}   (negative = you receive money)")
    print(f"Lowest / highest P&L on this plot: {total.min():.1f} / {total.max():.1f}")
    print("Breakevens:", [round(float(S[i]), 0) for i in cross] or "none")
    for leg in legs:
        name = leg.kind if leg.kind == "stock" else f"{leg.kind} {leg.strike:.0f}"
        plt.plot(S, leg_pnl(leg, S), "--", lw=1, alpha=0.6, label=f"{leg.qty:+g} {name}")
    plt.plot(S, total, "k", lw=2, label="Total")
    plt.axhline(0, c="grey", lw=0.5)
    plt.xlabel("SPX at expiry"); plt.ylabel("P&L (points)"); plt.title(title); plt.legend()
    plt.show()