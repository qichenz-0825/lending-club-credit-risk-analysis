"""Loan-level cash-flow model for risk-based pricing.

Each loan keeps its observed outcome (when it was paid off, or when it stopped
paying and how much was recovered), and the model re-prices it at any interest
rate. This answers: "what rate would this segment have needed to cover funding,
credit losses, costs and a target profit?"

All amounts are per $1 lent. Costs:
    cost of funds   discount rate (annual)
    servicing       annual % of the outstanding balance
    acquisition     one-off % of the amount lent, paid at origination
    target profit   annual % of the outstanding balance
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

TERM = 36
RECOVERY_LAG = 6      # months from the last payment to recovery cash
CHARGE_OFF_LAG = 5    # months a defaulted balance stays on the books (still funded)


def load_segment(con, where):
    """Loans in the matured cohort with each loan's outcome timing and recovery rate."""
    df = con.sql(f"""
        SELECT bad_flag,
               int_rate / 100 AS rate,
               funded_amnt,
               total_pymnt,
               funded_amnt - total_rec_prncp            AS unpaid_principal,
               recoveries - collection_recovery_fee     AS net_recovery,
               date_diff('month', issue_date, strptime(last_pymnt_d, '%b-%Y')) AS last_month
        FROM cohort
        WHERE bad_flag IS NOT NULL AND {where}
    """).df()
    # last_month: payoff month for good loans, last payment month for bad loans (never paid = 0)
    df["last_month"] = df["last_month"].fillna(0).clip(0, TERM).astype(int)
    unpaid = df["unpaid_principal"].where(df["unpaid_principal"] > 0)
    df["recovery_rate"] = (df["net_recovery"] / unpaid).fillna(0).clip(0, 1).where(df["bad_flag"] == 1, 0)
    return df


def balance_schedule(rate):
    """Monthly payment and remaining balance after k payments (k = 0..36), per $1 lent."""
    i = rate / 12
    k = np.arange(TERM + 1)
    payment = i / (1 - (1 + i) ** -TERM)
    balance = (1 + i) ** k - payment * ((1 + i) ** k - 1) / i
    return payment, np.clip(balance, 0, None)


def cash_flows(df, rate):
    """Cash received and balance outstanding, by loan (rows) and month (columns)."""
    payment, balance = balance_schedule(rate)
    months = np.arange(TERM + RECOVERY_LAG + 1)
    last = df["last_month"].to_numpy()
    bad = df["bad_flag"].to_numpy() == 1
    rows = np.arange(len(df))

    cash = ((months >= 1) & (months <= last[:, None])) * payment
    # Good loans repay the remaining balance in their last month (early payoff)
    cash[rows[~bad], last[~bad]] += balance[last[~bad]]
    # Bad loans: recovery on the balance at default, received later
    recovery_month = np.minimum(last[bad] + RECOVERY_LAG, months[-1])
    cash[rows[bad], recovery_month] += df["recovery_rate"].to_numpy()[bad] * balance[last[bad]]

    # Balance that has to be funded and serviced each month
    sched = np.append(balance, np.zeros(RECOVERY_LAG))
    end = np.where(bad, last + CHARGE_OFF_LAG, last)
    frozen = np.where(bad, balance[last], 0)                    # a defaulted balance stops amortizing
    outstanding = np.where(months <= last[:, None], sched, frozen[:, None])
    outstanding = outstanding * (months < end[:, None])
    return cash, outstanding


def components(df, rate, cost_of_funds):
    """Present values per $1 lent: cash received, and discounted balance-years (cost base)."""
    cash, outstanding = cash_flows(df, rate)
    discount = (1 + cost_of_funds / 12) ** -np.arange(cash.shape[1])
    pv_cash = (cash * discount).sum(axis=1).mean()
    pv_balance_years = (outstanding * discount).sum(axis=1).mean() / 12
    return pv_cash, pv_balance_years


def profit(df, rate, cost_of_funds, servicing, acquisition):
    """NPV profit per $1 lent, and the discounted balance-years it was earned on."""
    pv_cash, pv_years = components(df, rate, cost_of_funds)
    return pv_cash - 1 - acquisition - servicing * pv_years, pv_years


def required_rate(df, cost_of_funds, servicing=0.0, acquisition=0.0, target=0.0):
    """Lowest rate at which NPV profit equals the target (annual % of balance)."""
    def gap(rate):
        p, years = profit(df, rate, cost_of_funds, servicing, acquisition)
        return p - target * years
    return brentq(gap, 0.001, 0.6)


def realized_cash(df):
    """Check: cash the model produces at each loan's own rate, in dollars."""
    total = 0.0
    for rate, group in df.groupby("rate"):
        cash, _ = cash_flows(group, rate)
        total += (cash.sum(axis=1) * group["funded_amnt"]).sum()
    return total


def profit_by_actual_rate(df, cost_of_funds, servicing, acquisition, buckets):
    """Profit of loans priced at different actual rates, each at its own rate."""
    rows = []
    df = df.assign(bucket=pd.cut(df["rate"], buckets, right=False))
    for bucket, g in df.groupby("bucket", observed=True):
        total, years = 0.0, 0.0
        for rate, loans in g.groupby("rate"):
            p, y = profit(loans, rate, cost_of_funds, servicing, acquisition)
            total += p * len(loans)
            years += y * len(loans)
        if bucket.left == buckets[0]:
            label = f"<{bucket.right:.0%}"
        elif bucket.right == buckets[-1]:
            label = f"{bucket.left:.0%}+"
        else:
            label = f"{bucket.left:.0%}–{bucket.right:.0%}"
        rows.append({"rate_bucket": label, "loans": len(g),
                     "avg_rate": g["rate"].mean(), "bad_rate": g["bad_flag"].mean(),
                     "profit_per_100": total / len(g) * 100, "profit_per_year": total / years})
    return pd.DataFrame(rows)
