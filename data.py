"""
data.py - simple access to OptionMetrics (WRDS), in the style of yfinance.

    from data import *

    get_spot("SPX", "2024-01-01", "2024-12-31")       index closes
    get_expiries("SPX", "2024-03-15")                 which expiries exist that day
    get_chain("SPX", "2024-03-15", dte=30)            one clean option chain
    get_contract("SPX", optionid, start, end)         one option followed day by day
    get_iv_history("SPX", start, end, days=30)        implied vol through time
    get_options("SPX", start, end, min_dte, max_dte)  many days of options (backtests)

All rates, yields and vols are decimals: 0.05 means 5%.
Each query is saved in data/ the first time, then loaded from disk.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

__all__ = ["get_spot", "get_expiries", "get_chain", "get_contract",
           "get_iv_history", "get_options", "get_rate", "get_div_yield"]

load_dotenv()
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

SECIDS = {"SPX": 108105}      # add more tickers here (look them up in optionm.secnmd)


# ---------------------------------------------------------------- public functions

def get_spot(ticker, start, end=None):
    """Daily closes, indexed by date. Leave out `end` for a single day."""
    secid = _secid(ticker)
    df = _query(f"spot_{secid}",
                f"select date, close from optionm.secprd where secid = {secid} order by date")
    df = df.set_index("date")
    df["close"] = df["close"].abs()          # negative = bid-ask average, not a real price
    out = df.loc[pd.Timestamp(start):pd.Timestamp(end or start)]
    if out.empty:
        raise ValueError(f"No {ticker} price between {start} and {end or start}: weekend, "
                         f"holiday, or outside your data (ends {df.index.max().date()}).")
    return out


def get_expiries(ticker, date):
    """One row per expiry available on `date`."""
    df = _day(ticker, date)
    return (df.groupby(["expiry", "series"])
              .agg(dte=("dte", "first"), n_options=("strike", "size"),
                   volume=("volume", "sum"), open_interest=("open_interest", "sum"))
              .reset_index())


def get_chain(ticker, date, dte=30, expiry=None, series="monthly", clean=True):
    """
    The option chain for ONE date and ONE expiry.

    dte     picks the expiry closest to this many days away
    expiry  or name the exact expiry, e.g. "2024-04-19" (overrides dte)
    series  "monthly" (SPX) or "weekly" (SPXW)
    clean   drop unusable quotes
    """
    df = _day(ticker, date)
    df = df[df["series"] == series]
    if expiry is not None:
        df = df[df["expiry"] == pd.Timestamp(expiry)]
    if df.empty:
        raise ValueError(f"No {series} options found. Try get_expiries('{ticker}', '{date}').")
    if expiry is None:
        dtes = df["dte"].unique()
        df = df[df["dte"] == dtes[np.abs(dtes - dte).argmin()]]

    n_raw = len(df)
    df = _clean(df) if clean else df
    spot = float(get_spot(ticker, date)["close"].iloc[0])
    exp, days = df["expiry"].iloc[0], int(df["dte"].iloc[0])
    df = df.assign(moneyness=df["strike"] / spot).sort_values("strike")
    return Chain(ticker=ticker, date=pd.Timestamp(date), expiry=exp, dte=days, spot=spot,
                 r=get_rate(date, days), q=get_div_yield(ticker, date, exp),
                 calls=df[df["type"] == "call"].reset_index(drop=True),
                 puts=df[df["type"] == "put"].reset_index(drop=True),
                 n_dropped=n_raw - len(df))


def get_contract(ticker, optionid, start, end):
    """One specific option, one row per day. Get `optionid` from a chain."""
    return (_options(ticker, start, end, f"and optionid = {int(optionid)}", f"id{int(optionid)}")
            .sort_values("date").set_index("date"))


def get_iv_history(ticker, start, end, days=30, delta=50):
    """
    Daily implied vol at a fixed maturity and delta (OptionMetrics' smoothed surface).
    delta=50 is at the money, -25 is a 25-delta put, 25 is a 25-delta call.
    """
    secid, flag = _secid(ticker), "C" if delta > 0 else "P"
    parts = [_query(f"iv_{secid}_{y}_{days}_{delta}",
                    f"""select date, impl_volatility as iv from optionm.vsurfd{y}
                        where secid = {secid} and days = {int(days)}
                          and delta = {int(delta)} and cp_flag = '{flag}' order by date""")
             for y in _years(start, end)]
    return pd.concat(parts).set_index("date").loc[pd.Timestamp(start):pd.Timestamp(end)]


def get_options(ticker, start, end, min_dte=0, max_dte=60, clean=True):
    """Every option over many days, in one long table. For backtests."""
    df = _options(ticker, start, end,
                  f"and (exdate - date) between {int(min_dte)} and {int(max_dte)}",
                  f"dte{int(min_dte)}-{int(max_dte)}")
    return (_clean(df) if clean else df).reset_index(drop=True)


def get_rate(date, days):
    """Risk-free rate for a maturity in days (decimal, continuously compounded)."""
    date = pd.Timestamp(date)
    df = _query(f"zero_{date.year}",
                f"""select date, days, rate from optionm.zerocd
                    where date between '{date.year}-01-01' and '{date.year}-12-31'""")
    df = df[df["date"] <= date]
    if df.empty:
        raise ValueError(f"No interest rate data for {date.date()}.")
    curve = df[df["date"] == df["date"].max()].sort_values("days")
    return float(np.interp(days, curve["days"], curve["rate"])) / 100


def get_div_yield(ticker, date, expiry=None):
    """Index dividend yield (decimal, continuously compounded)."""
    secid, date = _secid(ticker), pd.Timestamp(date)
    df = _query(f"div_{secid}_{date.year}",
                f"""select * from optionm.idxdvd where secid = {secid}
                    and date between '{date.year}-01-01' and '{date.year}-12-31'""")
    df = df[df["date"] == date].dropna(subset=["rate"])
    if df.empty:
        raise ValueError(f"No dividend yield for {ticker} on {date.date()}.")
    if expiry is not None and "expiration" in df and df["expiration"].notna().any():
        gap = (pd.to_datetime(df["expiration"]) - pd.Timestamp(expiry)).abs()
        df = df.loc[[gap.idxmin()]]
    return float(df["rate"].iloc[0]) / 100


@dataclass
class Chain:
    """What get_chain returns: two tables plus the numbers you need to price them."""
    ticker: str
    date: pd.Timestamp
    expiry: pd.Timestamp
    dte: int
    spot: float
    r: float
    q: float
    calls: pd.DataFrame = field(repr=False)
    puts: pd.DataFrame = field(repr=False)
    n_dropped: int = 0

    @property
    def T(self):
        """Time to expiry in years."""
        return self.dte / 365

    @property
    def forward(self):
        return self.spot * np.exp((self.r - self.q) * self.T)

    @property
    def pairs(self):
        """Call and put side by side at each strike (suffixes _c and _p)."""
        cols = ["strike", "bid", "ask", "mid", "iv", "delta"]
        return self.calls[cols].merge(self.puts[cols], on="strike", suffixes=("_c", "_p"))

    @property
    def otm(self):
        """Out-of-the-money options only: puts below the forward, calls above. The smile."""
        return pd.concat([self.puts[self.puts["strike"] < self.forward],
                          self.calls[self.calls["strike"] >= self.forward]], ignore_index=True)

    def __repr__(self):
        return (f"{self.ticker} chain on {self.date.date()}, expiry {self.expiry.date()} "
                f"({self.dte} days)\n"
                f"spot {self.spot:.2f} | forward {self.forward:.2f} | "
                f"r {self.r:.2%} | q {self.q:.2%}\n"
                f"{len(self.calls)} calls, {len(self.puts)} puts "
                f"({self.n_dropped} bad quotes dropped)")


# ---------------------------------------------------------------- internals (ignore)

_db = None

def _query(name, sql):
    """Run SQL once, then load it from data/<name>.parquet."""
    global _db
    path = DATA_DIR / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if _db is None:
        import wrds
        _db = wrds.Connection(wrds_username=os.environ["WRDS_USERNAME"])
    df = _db.raw_sql(sql)
    for c in df.columns:
        if c in ("date", "exdate", "expiration"):
            df[c] = pd.to_datetime(df[c])
        elif c not in ("cp_flag", "symbol", "optionid"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    if not df.empty:                         # never save an empty result
        df.to_parquet(path)
    return df


def _secid(ticker):
    if ticker not in SECIDS:
        raise ValueError(f"Unknown ticker {ticker}. Add its secid to SECIDS in data.py.")
    return SECIDS[ticker]


def _years(start, end):
    return range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)


def _options(ticker, start, end, where, tag):
    """Raw options from the per-year tables, with readable column names."""
    secid, start, end = _secid(ticker), pd.Timestamp(start), pd.Timestamp(end)
    parts = []
    for y in _years(start, end):
        s = max(start, pd.Timestamp(y, 1, 1)).date()
        e = min(end, pd.Timestamp(y, 12, 31)).date()
        parts.append(_query(f"opt_{secid}_{s}_{e}_{tag}", f"""
            select date, exdate, cp_flag, symbol, optionid, strike_price / 1000.0 as strike,
                   best_bid as bid, best_offer as ask, impl_volatility as iv,
                   delta, gamma, vega, theta, volume, open_interest
            from optionm.opprcd{y}
            where secid = {secid} and date between '{s}' and '{e}' {where}"""))
    df = pd.concat([p for p in parts if not p.empty] or parts[:1], ignore_index=True)
    if df.empty:
        raise ValueError(f"No {ticker} options between {start.date()} and {end.date()}: "
                         "weekend, holiday, or outside your data.")
    weekly = df["symbol"].astype(str).str.startswith("SPXW")
    df["series"] = np.where(weekly, "weekly", "monthly")
    df["type"] = df["cp_flag"].map({"C": "call", "P": "put"})
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["dte"] = (df["exdate"] - df["date"]).dt.days
    df = df.rename(columns={"exdate": "expiry"})
    return df[["date", "expiry", "dte", "series", "type", "strike", "bid", "ask", "mid", "iv",
               "delta", "gamma", "vega", "theta", "volume", "open_interest", "optionid"]]


def _day(ticker, date):
    return _options(ticker, date, date, "", "all")


def _clean(df, max_rel_spread=0.5):
    """Drop zero bids, crossed quotes, missing IV, and spreads over 50% of mid."""
    return df[(df["bid"] > 0) & (df["ask"] >= df["bid"]) & df["iv"].notna()
              & ((df["ask"] - df["bid"]) / df["mid"] <= max_rel_spread)]