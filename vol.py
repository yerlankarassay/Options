import numpy as np

TRADING_DAYS = 252      # trading days in a year
MONTH = 21              # trading days in about 30 calendar days


def log_returns(price):
    """Daily returns: ln(today / yesterday)."""
    return np.log(price / price.shift(1)).dropna()


def realised_vol(price, window=MONTH):
    """How much the price actually moved over the PAST `window` days, as a yearly vol."""
    return log_returns(price).rolling(window).std() * np.sqrt(TRADING_DAYS)


def next_realised_vol(price, window=MONTH):
    """How much the price actually moved over the NEXT `window` days (known only later)."""
    return realised_vol(price, window).shift(-window)
    