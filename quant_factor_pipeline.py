import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

try:
    TZ_KR = ZoneInfo("Asia/Seoul")
    TZ_US = ZoneInfo("America/New_York")
except Exception:
    TZ_KR = timezone(timedelta(hours=9))
    TZ_US = timezone(timedelta(hours=-5))

# 1호 원형(TAA v2.2) 시그널 산출용 기초 1x ETF 7종
BASE_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
SAFE_ASSET = "SHY"
BASE_COLS = BASE_RISK_ASSETS + [SAFE_ASSET]

# 실제 레버리지 ETF 6종 (모두 2010년 2월 이전 상장 · 실제 보수·차입비용·변동성 끌림 반영)
LEV_ASSETS = ["SSO", "QLD", "UGL", "UBT", "UPRO", "TQQQ"]
ALL_EXEC_COLS = BASE_COLS + LEV_ASSETS

ETF_META = {
    "SPY": ("미국 S&P 500 (1x)", 1.0),
    "QQQ": ("미국 나스닥 100 (1x)", 1.0),
    "EWY": ("한국 MSCI (1x)", 1.0),
    "EFA": ("선진국 EAFE (1x)", 1.0),
    "GLD": ("금 현물 (1x)", 1.0),
    "TLT": ("미국 20년+ 장기채 (1x)", 1.0),
    "SHY": ("미국 1-3년 단기채 (대피)", 1.0),
    "SSO": ("S&P 500 2배 (ProShares)", 2.0),
    "QLD": ("나스닥 100 2배 (ProShares)", 2.0),
    "UGL": ("금 2배 (ProShares)", 2.0),
    "UBT": ("미국 장기채 2배 (ProShares)", 2.0),
    "UPRO": ("S&P 500 3배 (경고 비교)", 3.0),
    "TQQQ": ("나스닥 100 3배 (경고 비교)", 3.0),
}

# 기존 TAA v2.2와 100% 동일한 6개 서브 모델 (신규 파라미터 0개)
SUB_CANDIDATES = {
    "Fast_Top2": ((21, 63, 126), 2),
    "Fast_Top3": ((21, 63, 126), 3),
    "Bal_Top2": ((63, 126, 189), 2),
    "Bal_Top3": ((63, 126, 189), 3),
    "Slow_Top2": ((63, 126, 252), 2),
    "Slow_Top3": ((63, 126, 252), 3),
}

MODEL_VERSION = "v1.0"
PRIMARY_MODEL_NAME = "SmartLev_Eq2x"
WARMUP_DAYS = 252
BAND_THRESHOLD = 0.05
COST_BPS = 10.0
LOOKAHEAD_CUTOFF = 60
VALIDATION_MONTHS = 6


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def fetch_close_panel(period: str = "12y") -> pd.DataFrame:
    """13종 ETF 배치 다운로드 (모두 2010년 초 이전 상장 → 12년 전체 생존자 편향 0%)."""
    closed, today_us = is_us_closed()
    raw = yf.download(
        tickers=ALL_EXEC_COLS,
        period=period,
        auto_adjust=True,
        threads=True,
        progress=False,
    )
    if raw is None or raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        raise RuntimeError("yfinance batch download failed")

    close_df = raw["Close"].copy()
    if close_df.index.tz is not None:
        close_df.index = close_df.index.tz_localize(None)
    close_df.index = close_df.index.normalize()
    close_df = close_df[~close_df.index.duplicated(keep="last")].sort_index()
    if not closed:
        close_df = close_df[close_df.index.date < today_us]

    if "SPY" not in close_df.columns or SAFE_ASSET not in close_df.columns:
        raise RuntimeError("Missing SPY or SHY")

    master_idx = close_df["SPY"].replace(0, np.nan).dropna().index
    close_df = close_df.reindex(master_idx).replace(0, np.nan)

    for sym in ALL_EXEC_COLS:
        if sym not in close_df.columns or close_df[sym].dropna().empty:
            raise RuntimeError(f"Missing required ETF data: {sym}")

    return close_df[ALL_EXEC_COLS].ffill().bfill().copy()


def calc_taa_base_weights_at(px_base: pd.DataFrame, idx_i: int) -> tuple[dict[str, float], dict[str, int]]:
    """시점 idx_i 이하 기초 1x ETF 가격만으로 기존 TAA v2.2(Ensemble_All6) 비중 산출."""
    px_h = px_base.iloc[: idx_i + 1]
    cand_ws = []
    pick_counts = {s: 0 for s in BASE_RISK_ASSETS}

    for lbs, top_k in SUB_CANDIDATES.values():
        mom = {
            sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
            for sym in BASE_COLS
        }
        ranked = sorted(BASE_RISK_ASSETS, key=lambda x: mom[x], reverse=True)[:top_k]
        passed = [s for s in ranked if mom[s] > mom[SAFE_ASSET]]
        for s in passed:
            pick_counts[s] += 1

        w = {s: 0.0 for s in BASE_COLS}
        w[SAFE_ASSET] = (top_k - len(passed)) / top_k
        if passed:
            vols = px_h[passed].pct_change(fill_method=None).iloc[-60:].std().replace(0, np.nan).fillna(0.01)
            inv_v = 1.0 / vols
            rb = len(passed) / top_k
            for s in passed:
                w[s] = float(rb * inv_v[s] / inv_v.sum())
        cand_ws.append(w)

    avg_w = {s: float(np.mean([cw[s] for cw in cand_ws])) for s in BASE_COLS}
    tot = sum(avg_w.values())
    if tot > 0:
        avg_w = {k: v / tot for k, v in avg_w.items()}
    return avg_w, pick_counts


def map_base_to_exec_weights(base_w: dict[str, float], mode: str) -> dict[str, float]:
    """기초 1x 비중을 실제 체결 ETF(1x / 2x / 3x) 비중으로 결정론적 치환."""
    out = {c: 0.0 for c in ALL_EXEC_COLS}

    for sym, wt in base_w.items():
        if wt <= 0.0:
            continue
        if mode == "base_1x":
            out[sym] += wt
        elif mode == "eq_15x":
            if sym == "SPY":
                out["SPY"] += wt * 0.5
                out["SSO"] += wt * 0.5
            elif sym == "QQQ":
                out["QQQ"] += wt * 0.5
                out["QLD"] += wt * 0.5
            else:
                out[sym] += wt
        elif mode == "eq_2x":
            if sym == "SPY":
                out["SSO"] += wt
            elif sym == "QQQ":
                out["QLD"] += wt
            else:
                out[sym] += wt
        elif mode == "multi_2x":
            swap = {"SPY": "SSO", "QQQ": "QLD", "GLD": "UGL", "TLT": "UBT"}
            out[swap.get(sym, sym)] += wt
        elif mode == "multi_15x":
            swap = {"SPY": "SSO", "QQQ": "QLD", "GLD": "UGL", "TLT": "UBT"}
            if sym in swap:
                out[sym] += wt * 0.5
                out[swap[sym]] += wt * 0.5
            else:
                out[sym] += wt
        elif mode == "eq_3x":
            if sym == "SPY":
                out["UPRO"] += wt
            elif sym == "QQQ":
                out["TQQQ"] += wt
            else:
                out[sym] += wt
        else:
            out[sym] += wt

    tot = sum(out.values())
    if tot > 0:
        out = {k: v / tot for k, v in out.items()}
    return out


def calc_effective_leverage(w_map: dict[str, float]) -> float:
    return float(sum(wt * ETF_META[sym][1] for sym, wt in w_map.items()))


def run_smart_lev_engine(
    close_df: pd.DataFrame,
    mode: str = "eq_2x",
    band_threshold: float = BAND_THRESHOLD,
    cost_bps: float = COST_BPS,
) -> dict:
    px_base = close_df[BASE_COLS]
    idx = close_df.index
    n = len(idx)

    rebal_indices = [
        i for i in range(WARMUP_DAYS, n - 2)
        if idx[i].month != idx[i + 1].month
    ]
    if not rebal_indices:
        raise RuntimeError("No rebalance dates found")

    exec_map: dict[int, dict[str, float]] = {}
    rebal_records: list[dict] = []

    for i in rebal_indices:
        base_w, _ = calc_taa_base_weights_at(px_base, i)
        mapped_w = map_base_to_exec_weights(base_w, mode=mode)
        exec_map[i + 1] = mapped_w
        rebal_records.append({
            "sig_idx": i,
            "exec_idx": i + 1,
            "sig_date": idx[i].strftime("%Y-%m-%d"),
            "exec_date": idx[i + 1].strftime("%Y-%m-%d"),
            "base_weights": dict(base_w),
            "weights": dict(mapped_w),
            "eff_lev": calc_effective_leverage(mapped_w),
        })

    ret_mat = close_df[ALL_EXEC_COLS].pct_change(fill_method=None).fillna(0.0).values.astype(float)
    lev_vec = np.array([ETF_META[c][1] for c in ALL_EXEC_COLS], dtype=float)

    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)
    eff_lev_arr = np.ones(n, dtype=float)

    w = np.zeros(len(ALL_EXEC_COLS), dtype=float)
    w[ALL_EXEC_COLS.index(SAFE_ASSET)] = 1.0

    for t in range(1, n):
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t))
        eff_lev_arr[t] = float(np.dot(w, lev_vec))

        w_after = w * (1.0 + r_t)
        denom = w_after.sum()
        if denom > 0:
            w = w_after / denom

        cost = 0.0
        if t in exec_map:
            target = np.array([exec_map[t][c] for c in ALL_EXEC_COLS], dtype=float)
            if band_threshold > 0:
                diff = np.abs(target - w)
                if np.all(diff < band_threshold):
                    eff_target = w.copy()
                else:
                    moved = diff >= band_threshold
                    eff_target = w.copy()
                    avail = 1.0 - float(w[~moved].sum())
                    m_sum = float(target[moved].sum())
                    if m_sum > 0.0 and avail >= 0.0:
                        eff_target[moved] = target[moved] * (avail / m_sum)
                    else:
                        eff_target = target.copy()
            else:
                eff_target = target.copy()

            traded = float(np.abs(eff_target - w).sum())
            cost = traded * (cost_bps / 10000.0)
            one_way_to[t] = traded / 2.0
            w = eff_target

        net_rets[t] = gross_r - cost

    # 실시간 최신 종가 프리뷰
    last_i = n - 1
    live_base_w, live_picks = calc_taa_base_weights_at(px_base, last_i)
    live_weights = map_base_to_exec_weights(live_base_w, mode=mode)
    cur_drift_weights = {c: float(w[j]) for j, c in enumerate(ALL_EXEC_COLS)}

    return {
        "net_r": pd.Series(net_rets, index=idx),
        "one_way_to": pd.Series(one_way_to, index=idx),
        "eff_lev": pd.Series(eff_lev_arr, index=idx),
        "exec_map": exec_map,
        "rebal_records": rebal_records,
        "oos_start": rebal_indices[0] + 1,
        "live_base_weights": live_base_w,
        "live_weights": live_weights,
        "live_pick_counts": live_picks,
        "live_eff_lev": calc_effective_leverage(live_weights),
        "cur_drift_weights": cur_drift_weights,
    }


def verify_no_lookahead(close_df: pd.DataFrame, full_res: dict, mode: str = "eq_2x", cutoff: int = LOOKAHEAD_CUTOFF) -> dict:
    if len(close_df) <= WARMUP_DAYS + cutoff + 40:
        return {"passed": False, "detail": "데이터 부족"}

    close_trunc = close_df.iloc[:-cutoff].copy()
    trunc_res = run_smart_lev_engine(close_trunc, mode=mode)

    check_end = len(close_trunc) - 2
    max_w_diff = 0.0
    for exec_t, wt_map in trunc_res["exec_map"].items():
        if exec_t >= check_end:
            continue
        wf_map = full_res["exec_map"].get(exec_t, {})
        for k in set(wf_map.keys()) | set(wt_map.keys()):
            max_w_diff = max(max_w_diff, abs(wf_map.get(k, 0.0) - wt_map.get(k, 0.0)))

    s_idx = full_res["oos_start"]
    r_full = full_res["net_r"].iloc[s_idx:check_end]
    r_trunc = trunc_res["net_r"].iloc[s_idx:check_end]
    max_r_diff = float(np.max(np.abs(r_full.values - r_trunc.values))) if len(r_full) else 0.0

    passed = (max_w_diff < 1e-12) and (max_r_diff < 1e-12)
    checked = max(0, check_end - s_idx)
    detail = (
        f"PASS ({cutoff}d 절단 · {checked}거래일 100% 일치)"
        if passed
        else f"FAIL (비중차 {max_w_diff:.2e} · 수익차 {max_r_diff:.2e})"
    )
    return {"passed": passed, "detail": detail}


def check_outliers(close_df: pd.DataFrame, syms: list[str], z_thresh: float = 4.0, recent_days: int = 60) -> dict:
    rets = close_df[syms].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    std = rets.std().replace(0, np.nan)
    z = (rets - rets.mean()) / std
    recent = z.iloc[-recent_days:]
    hits = []
    for sym in syms:
        s = recent[sym].dropna()
        extreme = s[s.abs() > z_thresh]
        if not extreme.empty:
            worst_dt = extreme.abs().idxmax()
            hits.append(f"{sym}({worst_dt.strftime('%m-%d')}:{extreme.loc[worst_dt]:+.1f}σ)")
    return {"clean": len(hits) == 0, "count": len(hits), "hits": hits[:4]}


def calc_kelly_leverage(strat_r: pd.Series, rf_r: pd.Series) -> tuple[float, float]:
    ex = (strat_r - rf_r).dropna()
    if len(ex) < 20 or float(ex.var(ddof=1)) <= 1e-12:
        return 0.0, 0.0
    full_k = float(ex.mean() / ex.var(ddof=1))
    return full_k, full_k * 0.5


def calc_mdd_duration(eq: pd.Series) -> tuple[int, int]:
    if len(eq) == 0:
        return 0, 0
    hwm = eq.cummax().values
    vals = eq.values
    max_dur, cur_dur = 0, 0
    for val, peak in zip(vals, hwm):
        if val >= peak - 1e-12:
            cur_dur = 0
        else:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
    return int(max_dur), int(cur_dur)


def calc_metrics(r: pd.Series, to: pd.Series | None = None, lev: pd.Series | None = None, fixed_lev: float = 1.0) -> dict:
    eq = (1.0 + r).cumprod()
    years = len(r) / 252.0
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if (years > 0 and eq.iloc[-1] > 0) else 0.0
    vol = float(r.std() * np.sqrt(252.0)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() / r.std()) * np.sqrt(252.0)) if (len(r) > 1 and r.std() > 0) else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) else 0.0
    mdd_dur_days, cur_dd_days = calc_mdd_duration(eq)
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_rate = float((m_ret > 0).mean()) if len(m_ret) else 0.0
    ann_to = float(to.sum() / years * 100.0) if (to is not None and years > 0) else 0.0
    avg_lev = float(lev.mean()) if (lev is not None and len(lev) > 0) else fixed_lev

    return {
        "cagr": cagr * 100.0,
        "vol": vol * 100.0,
        "sharpe": sharpe,
        "mdd": mdd * 100.0,
        "mdd_dur_days": mdd_dur_days,
        "mdd_dur_mo": mdd_dur_days / 21.0,
        "cur_dd_days": cur_dd_days,
        "calmar": calmar,
        "win_rate": win_rate * 100.0,
        "ann_to": ann_to,
        "avg_lev": avg_lev,
        "equity": eq,
    }


def weights_to_str(w: dict[str, float]) -> str:
    items = [(k, v * 100.0) for k, v in sorted(w.items(), key=lambda x: (-x[1], x[0])) if v >= 0.005]
    return " | ".join(f"{k}:{v:.1f}%" for k, v in items)


def parse_weights_str(s: str) -> dict[str, float]:
    out = {}
    for part in str(s).split("|"):
        part = part.strip()
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = float(v.replace("%", "").strip()) / 100.0
    return out


def update_signal_log(
    log_path: Path,
    close_df: pd.DataFrame,
    last_rebal: dict,
    now_str: str,
) -> tuple[pd.DataFrame, dict]:
    cols = [
        "signal_date", "model", "eff_lev", "target_weights", "entry_date", "eval_date",
        "port_ret_pct", "spy_ret_pct", "qqq_ret_pct", "excess_spy_pct", "status", "logged_at_kst",
    ]
    if log_path.exists():
        df = pd.read_csv(log_path, dtype=str)
    else:
        df = pd.DataFrame(columns=cols)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
        df[c] = df[c].fillna("")

    sig_date = last_rebal["sig_date"]
    if sig_date not in set(df["signal_date"].astype(str).tolist()):
        new_row = {
            "signal_date": sig_date,
            "model": PRIMARY_MODEL_NAME,
            "eff_lev": f"{last_rebal['eff_lev']:.2f}x",
            "target_weights": weights_to_str(last_rebal["weights"]),
            "entry_date": "",
            "eval_date": "",
            "port_ret_pct": "",
            "spy_ret_pct": "",
            "qqq_ret_pct": "",
            "excess_spy_pct": "",
            "status": "보유중",
            "logged_at_kst": now_str,
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df = df.sort_values("signal_date", ascending=True).reset_index(drop=True)

    cum_port, cum_spy, cum_qqq, closed_cnt = 1.0, 1.0, 1.0, 0
    for i in range(len(df)):
        sig_ts = pd.Timestamp(df.at[i, "signal_date"])
        fut = close_df.index[close_df.index > sig_ts]
        if len(fut) == 0:
            continue
        entry_ts = fut[0]
        entry_px = close_df.loc[entry_ts]
        w_map = parse_weights_str(df.at[i, "target_weights"])

        is_closed = False
        if i + 1 < len(df):
            next_sig_ts = pd.Timestamp(df.at[i + 1, "signal_date"])
            exit_cands = close_df.index[close_df.index > next_sig_ts]
            if len(exit_cands) > 0:
                exit_ts = exit_cands[0]
                is_closed = True
            else:
                exit_ts = close_df.index[-1]
        else:
            exit_ts = close_df.index[-1]
        exit_px = close_df.loc[exit_ts]

        port_r = 0.0
        for sym, wt in w_map.items():
            if sym in close_df.columns:
                p0, p1 = entry_px[sym], exit_px[sym]
                if pd.notna(p0) and pd.notna(p1) and float(p0) > 0:
                    port_r += wt * (float(p1) / float(p0) - 1.0)
        spy_r = float(exit_px["SPY"]) / float(entry_px["SPY"]) - 1.0
        qqq_r = float(exit_px["QQQ"]) / float(entry_px["QQQ"]) - 1.0
        ex_spy = port_r - spy_r
        held_d = int(((close_df.index >= entry_ts) & (close_df.index <= exit_ts)).sum())

        df.at[i, "entry_date"] = entry_ts.strftime("%Y-%m-%d")
        df.at[i, "eval_date"] = exit_ts.strftime("%Y-%m-%d")
        df.at[i, "port_ret_pct"] = f"{port_r * 100.0:+.2f}%"
        df.at[i, "spy_ret_pct"] = f"{spy_r * 100.0:+.2f}%"
        df.at[i, "qqq_ret_pct"] = f"{qqq_r * 100.0:+.2f}%"
        df.at[i, "excess_spy_pct"] = f"{ex_spy * 100.0:+.2f}%"
        df.at[i, "status"] = "확정" if is_closed else f"보유중({max(1, held_d)}d)"

        cum_port *= (1.0 + port_r)
        cum_spy *= (1.0 + spy_r)
        cum_qqq *= (1.0 + qqq_r)
        if is_closed:
            closed_cnt += 1

    df = df[cols].sort_values("signal_date", ascending=False)
    df.to_csv(log_path, index=False, encoding="utf-8-sig")

    return df, {
        "closed_months": closed_cnt,
        "total_months": len(df),
        "cum_port_pct": (cum_port - 1.0) * 100.0,
        "cum_spy_pct": (cum_spy - 1.0) * 100.0,
        "cum_qqq_pct": (cum_qqq - 1.0) * 100.0,
        "excess_spy_pct": (cum_port - cum_spy) * 100.0,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Quant Leverage v1.0 — 고샤프 스마트 레버리지 (TAA v2.2 + SSO/QLD)</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #191919; color: #e6e6e6;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", sans-serif;
    padding: 3px; overflow-x: hidden;
    scrollbar-width: thin; scrollbar-color: #2e2e2e #191919;
  }
  ::-webkit-scrollbar { width: 5px; height: 5px; }
  ::-webkit-scrollbar-track { background: #191919; }
  ::-webkit-scrollbar-thumb { background: #2e2e2e; border-radius: 3px; }
  .card { background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: 8px 10px; }
  .head { display: flex; flex-direction: column; gap: 2px; margin-bottom: 5px; padding-right: 95px; }
  .head h2 { font-size: 13px; font-weight: 700; color: #f3f3f3; }
  .meta { font-size: 9.8px; color: #8b949e; }
  .top-bar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; margin-bottom: 6px; }
  .diag-bar { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill { font-size: 9.5px; padding: 2px 7px; border-radius: 5px; background: #191919; border: 1px solid #2e2e2e; color: #c9d1d9; }
  .pill.ok { border-color: #244a34; background: #16261d; color: #3fb950; font-weight: 600; }
  .pill.warn { border-color: #4c3f1d; background: #262115; color: #e3b341; font-weight: 600; }
  .pill.danger { border-color: #5a2626; background: #2b1818; color: #ff7b72; font-weight: 600; }
  .pill.blue { border-color: #1f4266; background: #132030; color: #58a6ff; font-weight: 600; }
  .tabs { display: inline-flex; gap: 4px; background: #161616; padding: 2px; border-radius: 6px; border: 1px solid #2e2e2e; }
  .tab-btn { border: none; background: transparent; color: #8b949e; font-size: 10px; font-weight: 700; padding: 3px 9px; border-radius: 4px; cursor: pointer; }
  .tab-btn.active { background: #2a1d11; color: #ffa657; }
  .tab-btn:hover:not(.active) { color: #e6e6e6; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .section-title { font-size: 11px; font-weight: 700; color: #c9d1d9; margin: 6px 0 3px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
  .panel { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 6px 8px; }
  .badge { display: inline-block; padding: 1.5px 7px; border-radius: 999px; font-size: 9.5px; font-weight: 700; background: #2a1d11; color: #ffa657; border: 1px solid #593b1a; }
  .w-row { display: flex; align-items: center; gap: 6px; margin: 3px 0; font-size: 10.2px; }
  .w-name { width: 165px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #58a6ff; border-radius: 4px; }
  .w-bar.lev { background: #ffa657; }
  .w-bar.safe { background: #e3b341; }
  .w-val { width: 42px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 9.8px; }
  th, td { padding: 2.2px 5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.32; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #271e15; }
  tr.hl2 { background: #16261d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .org { color: #ffa657; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .clip { max-width: 245px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .sub-note { margin-top: 4px; font-size: 9.3px; color: #8b949e; line-height: 1.38; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 5px; height: 142px; margin-top: 5px; }
  @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } .head { padding-right: 0; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Quant Leverage v1.0 — 고샤프 스마트 레버리지 (TAA v2.2 시그널 100% 유지 · SPY→SSO / QQQ→QLD 실주가 · 10bps)</h2>
    <div class="meta">OOS: __OOS_PERIOD__ | 직전 월말 확정: __REBAL_DATE__ | 기준 종가: __LIVE_DATE__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">1. 실전 요약 · 비중 · 봉인 로그</button>
      <button class="tab-btn" onclick="switchTab('tab-map', this)">2. TAA 시그널 · 2x 치환 매핑</button>
      <button class="tab-btn" onclick="switchTab('tab-val', this)">3. 켈리 진단 · 3x 경고 · 연도별</button>
    </div>
  </div>

  <!-- TAB 1 -->
  <div id="tab-live" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">1. 외표본(OOS) 성과 비교 — 실제 2배 ETF 주가(보수·차입금리·변동성 끌림 포함 · 생존자 편향 0%)</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
          <th>MDD 최대기간</th><th>칼마</th><th>연 변동성</th><th>평균 실효배수</th><th>연 회전율</th>
        </tr>
      </thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>

    <div class="chart-box"><canvas id="eqChart"></canvas></div>

    <div class="grid-2" style="margin-top: 6px;">
      <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span style="font-size:11px; font-weight:700;">2. 실시간 목표 비중 미리보기 (SmartLev Eq2x)</span>
          <span class="badge">__REGIME_BADGE__</span>
        </div>
        __WEIGHT_BARS__
        <div class="sub-note">* <b>주황색 바</b>가 2배 ETF(`SSO`/`QLD`), <b>노란색 바</b>가 안전자산(`SHY`)입니다. 하락장 `SHY` 대피 구간에는 레버리지가 자동 `1.0x`로 축소됩니다.</div>
      </div>

      <div class="panel">
        <div style="font-size:11px; font-weight:700; margin-bottom:4px;">3. 6개월 실시간 봉인 검증 &amp; 켈리·배수 안전선</div>
        <table>
          <thead><tr><th>항목</th><th>현재 수치</th><th>기준 · 해석</th></tr></thead>
          <tbody>__SUB_ROWS__</tbody>
        </table>
        <div class="sub-note">* <b>신규 파라미터 0개:</b> 기존 TAA v2.2 시그널을 그대로 쓰고 미국 주식 슬롯만 실제 `SSO`/`QLD`로 실행합니다(국내 ISA 불가 · 해외직투 전용).</div>
      </div>
    </div>

    <div class="section-title">4. 월말 실전 봉인 로그 (6개월 페이퍼 검증용 · quant_factor_signals_log.csv · 최근 6건)</div>
    <table>
      <thead>
        <tr>
          <th>시그널일</th><th>모델</th><th>실효배수</th><th>봉인 목표 비중</th><th>진입일</th><th>평가일</th>
          <th>모델</th><th>SPY</th><th>QQQ</th><th>vs SPY</th><th>상태</th>
        </tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <!-- TAB 2 -->
  <div id="tab-map" class="tab-pane">
    <div class="section-title" style="margin-top:2px;">기초 1x 자산 모멘텀 시그널 → Smart Leverage 체결 티커 매핑표 (기준 종가: __LIVE_DATE__)</div>
    <table>
      <thead>
        <tr>
          <th>기초 자산</th><th>1M</th><th>3M</th><th>6M</th><th>12M</th><th>vs SHY</th>
          <th>60d 변동성</th><th>6모델 채택</th><th>원형(1x) 비중</th><th>Eq2x 치환 티커</th><th>Multi2x 치환 티커</th>
        </tr>
      </thead>
      <tbody>__MAP_ROWS__</tbody>
    </table>
    <div class="sub-note">__SHY_BENCH_NOTE__</div>

    <div class="panel" style="margin-top: 8px;">
      <div style="font-size:11px; font-weight:700; margin-bottom:4px;">오늘 기준 모드별 실시간 포트폴리오 비교</div>
      <table>
        <thead><tr><th>레버리지 모드</th><th>현재 실효배수</th><th>목표 포트폴리오 비중</th></tr></thead>
        <tbody>__MODE_PREVIEW_ROWS__</tbody>
      </table>
    </div>
  </div>

  <!-- TAB 3 -->
  <div id="tab-val" class="tab-pane">
    <div class="grid-2" style="margin-top: 2px;">
      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">A. 켈리(Kelly) 안전선 · 변동성 체급 진단</div>
        <table>
          <thead><tr><th>진단 항목</th><th>측정 수치</th><th>해석</th></tr></thead>
          <tbody>__KELLY_ROWS__</tbody>
        </table>
      </div>

      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">B. 레버리지 단계별 비교 (1x → 1.5x → 2x → 3x 경고 · 비용 스트레스)</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>평균배수</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="panel" style="margin-top: 8px;">
      <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">C. 연도별 OOS 수익률 비교 (스마트 레버리지 vs 단순 2배 존버 vs 벤치마크)</div>
      <table>
        <thead><tr><th>연도</th><th>SmartLev Eq2x</th><th>Multi 2x</th><th>TAA 1x (원형)</th><th>SSO 2x 존버</th><th>SPY</th><th>QQQ</th></tr></thead>
        <tbody>__YEARLY_ROWS__</tbody>
      </table>
      <div class="sub-note">__CONSISTENCY_NOTE__</div>
    </div>
  </div>
</div>

<script>
const chartData = __CHART_JSON__;
window._eqChart = new Chart(document.getElementById('eqChart'), {
  type: 'line',
  data: {
    labels: chartData.labels,
    datasets: [
      { label: 'SmartLev Eq2x (주력 · SSO/QLD)', data: chartData.eq2, borderColor: '#ffa657', borderWidth: 2.2, pointRadius: 0 },
      { label: 'Multi 2x (+UGL/UBT)', data: chartData.m2, borderColor: '#3fb950', borderWidth: 1.8, pointRadius: 0 },
      { label: 'SmartLev 1.5x (완만)', data: chartData.eq15, borderColor: '#d2a8ff', borderWidth: 1.3, pointRadius: 0 },
      { label: 'SSO 2x 단순보유', data: chartData.sso, borderColor: '#ff7b72', borderWidth: 1.2, borderDash: [3, 2], pointRadius: 0 },
      { label: 'TAA v2.2 (1x 원형)', data: chartData.base, borderColor: '#58a6ff', borderWidth: 1.3, pointRadius: 0 },
      { label: 'QQQ 단순보유', data: chartData.qqq, borderColor: '#bc8cff', borderWidth: 1.1, borderDash: [4, 3], pointRadius: 0 },
      { label: 'SPY 단순보유', data: chartData.spy, borderColor: '#8b949e', borderWidth: 1.0, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { labels: { color: '#c9d1d9', font: { size: 8.8 }, boxWidth: 10, padding: 5 } },
      tooltip: { callbacks: { label: ctx => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}` } }
    },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 10, font: { size: 9 } }, grid: { color: '#262626' } },
      y: { type: 'logarithmic', ticks: { color: '#8b949e', font: { size: 9 } }, grid: { color: '#262626' }, title: { display: true, text: '기준=100 (로그)', color: '#8b949e', font: { size: 9 } } }
    }
  }
});

function switchTab(tabId, btn) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById(tabId).classList.add('active');
  btn.classList.add('active');
  if (tabId === 'tab-live' && window._eqChart) {
    window._eqChart.resize();
  }
}
</script>
</body>
</html>
"""


def main() -> None:
    close_df = fetch_close_panel(period="12y")
    daily_ret = close_df.pct_change(fill_method=None).fillna(0.0)

    # 1) 모든 레버리지 단계 백테스트 (실제 ETF 수정주가 반영)
    res_base = run_smart_lev_engine(close_df, mode="base_1x", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    res_eq15 = run_smart_lev_engine(close_df, mode="eq_15x", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    res_eq2 = run_smart_lev_engine(close_df, mode="eq_2x", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    res_m15 = run_smart_lev_engine(close_df, mode="multi_15x", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    res_m2 = run_smart_lev_engine(close_df, mode="multi_2x", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    res_eq3 = run_smart_lev_engine(close_df, mode="eq_3x", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    res_eq2_c20 = run_smart_lev_engine(close_df, mode="eq_2x", band_threshold=BAND_THRESHOLD, cost_bps=20.0)
    res_eq2_nb = run_smart_lev_engine(close_df, mode="eq_2x", band_threshold=0.0, cost_bps=COST_BPS)

    oos_s = res_eq2["oos_start"]
    oos_slice = slice(oos_s, None)

    r_base = res_base["net_r"].iloc[oos_slice]
    r_eq15 = res_eq15["net_r"].iloc[oos_slice]
    r_eq2 = res_eq2["net_r"].iloc[oos_slice]
    r_m2 = res_m2["net_r"].iloc[oos_slice]
    r_eq3 = res_eq3["net_r"].iloc[oos_slice]
    r_shy = daily_ret[SAFE_ASSET].iloc[oos_slice]
    r_spy = daily_ret["SPY"].iloc[oos_slice]
    r_qqq = daily_ret["QQQ"].iloc[oos_slice]
    r_sso = daily_ret["SSO"].iloc[oos_slice]
    r_qld = daily_ret["QLD"].iloc[oos_slice]

    st_eq2 = calc_metrics(r_eq2, res_eq2["one_way_to"].iloc[oos_slice], res_eq2["eff_lev"].iloc[oos_slice])
    st_m2 = calc_metrics(r_m2, res_m2["one_way_to"].iloc[oos_slice], res_m2["eff_lev"].iloc[oos_slice])
    st_eq15 = calc_metrics(r_eq15, res_eq15["one_way_to"].iloc[oos_slice], res_eq15["eff_lev"].iloc[oos_slice])
    st_base = calc_metrics(r_base, res_base["one_way_to"].iloc[oos_slice], res_base["eff_lev"].iloc[oos_slice])
    st_sso = calc_metrics(r_sso, fixed_lev=2.0)
    st_qld = calc_metrics(r_qld, fixed_lev=2.0)
    st_qqq = calc_metrics(r_qqq, fixed_lev=1.0)
    st_spy = calc_metrics(r_spy, fixed_lev=1.0)

    # 2) 무결성 & 켈리 진단
    la = verify_no_lookahead(close_df, res_eq2, mode="eq_2x", cutoff=LOOKAHEAD_CUTOFF)
    out_check = check_outliers(close_df, ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT", "SSO", "QLD"])
    full_k, half_k = calc_kelly_leverage(r_base, r_shy)
    _, half_k_6m = calc_kelly_leverage(r_base.iloc[-126:], r_shy.iloc[-126:])
    half_k_6m_clamped = max(0.0, min(2.0, half_k_6m))

    # 3) 봉인 로그 갱신
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    live_date = close_df.index[-1].strftime("%Y-%m-%d")
    last_rebal = res_eq2["rebal_records"][-1]
    log_df, fwd = update_signal_log(Path("quant_factor_signals_log.csv"), close_df, last_rebal, now_str)

    # 4) 상단 진단 배지
    la_cls = "ok" if la["passed"] else "danger"
    out_cls = "ok" if out_check["clean"] else "warn"
    out_txt = "4σ 이상치: 없음" if out_check["clean"] else f"4σ 이상치 {out_check['count']}건: {', '.join(out_check['hits'][:2])}"
    prog_cls = "ok" if fwd["closed_months"] >= VALIDATION_MONTHS else "blue"
    kelly_ok = st_eq2["avg_lev"] <= max(1.0, half_k)
    diag_badges = "".join([
        "<span class='pill ok'>생존자 편향: 0% (실제 2x ETF 주가)</span>",
        f"<span class='pill {la_cls}'>선행편향: {la['detail']}</span>",
        f"<span class='pill {'ok' if kelly_ok else 'warn'}'>OOS Half-Kelly: {half_k:.2f}x (현재 평균 {st_eq2['avg_lev']:.2f}x)</span>",
        f"<span class='pill {prog_cls}'>6M 검증: {fwd['closed_months']}/{VALIDATION_MONTHS}개월 확정</span>",
        f"<span class='pill {out_cls}'>{out_txt}</span>",
    ])

    # 5) 성과 비교 표
    perf_list = [
        ("SmartLev Eq2x (주력 · SPY→SSO / QQQ→QLD)", st_eq2, "hl"),
        ("SmartLev Multi 2x (+GLD→UGL / TLT→UBT)", st_m2, "hl2"),
        ("SmartLev 1.5x (미국주식 1x·2x 반반)", st_eq15, ""),
        ("TAA v2.2 (1호 원형 · 1.0x 무레버리지)", st_base, ""),
        ("SSO 단순보유 (S&P 500 2배 존버)", st_sso, ""),
        ("QQQ 단순보유 (나스닥 100 1x)", st_qqq, ""),
        ("SPY 단순보유 (S&P 500 1x)", st_spy, ""),
    ]
    perf_rows = []
    for label, st, rc in perf_list:
        attr = f" class='{rc}'" if rc else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.85 else "warn")
        to_str = f"{st['ann_to']:.0f}%" if st["ann_to"] > 0 else "-"
        perf_rows.append(
            f"<tr{attr}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)</td><td>{st['calmar']:.2f}</td>"
            f"<td>{st['vol']:.1f}%</td><td>{st['avg_lev']:.2f}x</td><td>{to_str}</td></tr>"
        )

    # 6) 실시간 목표 비중 바
    live_w = res_eq2["live_weights"]
    regime_badge = f"현재 실효배수 {res_eq2['live_eff_lev']:.2f}x (2x 비중 {(live_w['SSO'] + live_w['QLD']) * 100:.1f}%)"
    weight_bars = []
    for sym, w_val in sorted(live_w.items(), key=lambda x: (-x[1], x[0])):
        if w_val < 0.005:
            continue
        pct = w_val * 100.0
        nm, mult = ETF_META[sym]
        bar_cls = "w-bar safe" if sym == SAFE_ASSET else ("w-bar lev" if mult > 1.0 else "w-bar")
        lbl = f"{sym} · {nm}"
        weight_bars.append(
            f"<div class='w-row'><span class='w-name'>{lbl}</span>"
            f"<div class='w-bar-bg'><div class='{bar_cls}' style='width:{min(100.0, pct):.1f}%'></div></div>"
            f"<span class='w-val'>{pct:.1f}%</span></div>"
        )

    # 7) 6개월 봉인 진행 현황 & 밴드 체크
    drift_w = res_eq2["cur_drift_weights"]
    band_hits = [
        f"{sym}({(live_w[sym] - drift_w[sym]) * 100.0:+.1f}%p)"
        for sym in ALL_EXEC_COLS
        if abs(live_w[sym] - drift_w[sym]) >= BAND_THRESHOLD
    ]
    ex_cls = "pos" if fwd["excess_spy_pct"] >= 0 else "danger"
    sub_rows = "".join([
        f"<tr><td><b>봉인 검증 진행</b></td><td class='org'>{fwd['closed_months']} / {VALIDATION_MONTHS}개월 확정</td><td>월말 마감마다 자동 봉인 (총 {fwd['total_months']}건)</td></tr>",
        f"<tr><td>실시간 누적 수익률</td><td class='ok'>{fwd['cum_port_pct']:+.2f}%</td><td>첫 봉인 진입일 이후 복리 누적</td></tr>",
        f"<tr><td>SPY / QQQ 동일기간</td><td>{fwd['cum_spy_pct']:+.2f}% / {fwd['cum_qqq_pct']:+.2f}%</td><td>초과(vs SPY): <span class='{ex_cls}'>{fwd['excess_spy_pct']:+.2f}%p</span></td></tr>",
        f"<tr><td>±5%p 밴드 이탈 ({len(band_hits)})</td><td class='warn'>{', '.join(band_hits[:3]) if band_hits else '없음 (유지)'}</td><td>직전 월말 이후 드리프트 대비</td></tr>",
        f"<tr><td>6M Half-Kelly 경고등</td><td class='{'ok' if half_k_6m_clamped >= 1.0 else 'warn'}'>{half_k_6m_clamped:.2f}x</td><td>최근 6개월 원형 TAA 초과수익 기반 (참고용)</td></tr>",
    ])

    # 8) Tab 2 — TAA 기초 1x 시그널 → 치환 매핑표
    px_b = close_df[BASE_COLS]
    ret_b = px_b.pct_change(fill_method=None)
    shy_r1 = float(px_b[SAFE_ASSET].iloc[-1] / px_b[SAFE_ASSET].iloc[-22] - 1.0) * 100.0
    shy_r3 = float(px_b[SAFE_ASSET].iloc[-1] / px_b[SAFE_ASSET].iloc[-64] - 1.0) * 100.0
    shy_r6 = float(px_b[SAFE_ASSET].iloc[-1] / px_b[SAFE_ASSET].iloc[-127] - 1.0) * 100.0
    shy_r12 = float(px_b[SAFE_ASSET].iloc[-1] / px_b[SAFE_ASSET].iloc[-253] - 1.0) * 100.0
    shy_avg = (shy_r1 + shy_r3 + shy_r6 + shy_r12) / 4.0

    swap_eq2 = {"SPY": "SSO (2x)", "QQQ": "QLD (2x)"}
    swap_m2 = {"SPY": "SSO (2x)", "QQQ": "QLD (2x)", "GLD": "UGL (2x)", "TLT": "UBT (2x)"}
    map_rows = []
    for sym in BASE_RISK_ASSETS:
        p0 = float(px_b[sym].iloc[-1])
        r1 = float(p0 / px_b[sym].iloc[-22] - 1.0) * 100.0
        r3 = float(p0 / px_b[sym].iloc[-64] - 1.0) * 100.0
        r6 = float(p0 / px_b[sym].iloc[-127] - 1.0) * 100.0
        r12 = float(p0 / px_b[sym].iloc[-253] - 1.0) * 100.0
        avg_m = (r1 + r3 + r6 + r12) / 4.0
        vs_shy = avg_m - shy_avg
        vs_html = f"<span class='pos'>PASS ({vs_shy:+.1f}%)</span>" if vs_shy > 0 else f"<span class='danger'>FAIL ({vs_shy:+.1f}%)</span>"
        vol60 = float(ret_b[sym].iloc[-60:].std(ddof=1) * np.sqrt(252.0) * 100.0)
        picks = res_eq2["live_pick_counts"].get(sym, 0)
        bw = res_eq2["live_base_weights"].get(sym, 0.0) * 100.0
        bw_html = f"<span class='org'>{bw:.1f}%</span>" if bw >= 0.5 else "-"
        map_rows.append(
            f"<tr><td><b>{sym}</b> · {ETF_META[sym][0]}</td><td>{r1:+.1f}%</td><td>{r3:+.1f}%</td>"
            f"<td>{r6:+.1f}%</td><td>{r12:+.1f}%</td><td>{vs_html}</td><td>{vol60:.1f}%</td>"
            f"<td>{picks}/6</td><td>{bw_html}</td><td class='{'org' if sym in swap_eq2 else ''}'>{swap_eq2.get(sym, sym + ' (1x)')}</td>"
            f"<td class='{'pos' if sym in swap_m2 else ''}'>{swap_m2.get(sym, sym + ' (1x)')}</td></tr>"
        )
    shy_bw = res_eq2["live_base_weights"].get(SAFE_ASSET, 0.0) * 100.0
    map_rows.append(
        f"<tr class='hl'><td><b>SHY</b> · 단기국채(대피)</td><td>{shy_r1:+.1f}%</td><td>{shy_r3:+.1f}%</td>"
        f"<td>{shy_r6:+.1f}%</td><td>{shy_r12:+.1f}%</td><td>기준선</td><td>-</td>"
        f"<td>대피</td><td class='warn'>{shy_bw:.1f}%</td><td>SHY (1x 유지)</td><td>SHY (1x 유지)</td></tr>"
    )
    shy_bench_note = (
        f"* 절대모멘텀 기준선 <b>SHY</b> 4구간 평균 <b>{shy_avg:+.1f}%</b>. "
        f"기초 자산이 하락해 SHY로 대피하면 자동으로 레버리지 ETF 비중이 0%가 되어 횡보·하락장 음의 복리를 차단합니다."
    )
    mode_preview_rows = "".join([
        f"<tr><td><b>SmartLev Eq2x (주력)</b></td><td class='org'>{res_eq2['live_eff_lev']:.2f}x</td><td>{weights_to_str(res_eq2['live_weights'])}</td></tr>",
        f"<tr><td>SmartLev Multi 2x (+금·채권 2x)</td><td class='pos'>{res_m2['live_eff_lev']:.2f}x</td><td>{weights_to_str(res_m2['live_weights'])}</td></tr>",
        f"<tr><td>SmartLev 1.5x (미국주식 반반)</td><td>{res_eq15['live_eff_lev']:.2f}x</td><td>{weights_to_str(res_eq15['live_weights'])}</td></tr>",
        f"<tr><td>TAA v2.2 (1x 원형)</td><td>1.00x</td><td>{weights_to_str(res_base['live_weights'])}</td></tr>",
    ])

    # 9) 봉인 로그 표
    log_rows = []
    for _, r in log_df.head(6).iterrows():
        ex = r["excess_spy_pct"]
        ex_c = "pos" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['signal_date']}</td><td>{r['model']}</td><td>{r['eff_lev']}</td>"
            f"<td class='clip' title='{r['target_weights']}'>{r['target_weights']}</td>"
            f"<td>{r['entry_date'] or '대기'}</td><td>{r['eval_date'] or '대기'}</td>"
            f"<td>{r['port_ret_pct'] or '대기'}</td><td>{r['spy_ret_pct'] or '-'}</td>"
            f"<td>{r['qqq_ret_pct'] or '-'}</td><td class='{ex_c}'>{ex or '-'}</td>"
            f"<td>{r['status']}</td></tr>"
        )

    # 10) Tab 3 — 켈리 진단 · 레버리지 사다리 Ablation · 연도별
    vol_ratio_spy = st_eq2["vol"] / st_spy["vol"] if st_spy["vol"] > 0 else 1.0
    cagr_boost = st_eq2["cagr"] - st_base["cagr"]
    sh_diff = st_eq2["sharpe"] - st_base["sharpe"]
    kelly_rows = "".join([
        f"<tr><td><b>원형 TAA 전체 OOS Full-Kelly / Half-Kelly</b></td><td class='ok'>{full_k:.2f}x / {half_k:.2f}x</td><td>Half-Kelly 이하가 장기 파산 방지 안전선</td></tr>",
        f"<tr><td>SmartLev Eq2x 평균 / 최대 실효배수</td><td class='org'>{st_eq2['avg_lev']:.2f}x / {float(res_eq2['eff_lev'].iloc[oos_slice].max()):.2f}x</td><td>SHY·비미국 자산 구간 자동 축소</td></tr>",
        f"<tr><td>원형 대비 CAGR 증폭 · 샤프 변화</td><td class='pos'>{cagr_boost:+.2f}%p / {sh_diff:+.2f}</td><td>실제 SSO/QLD 차입·변동성 끌림 차감 후 순효과</td></tr>",
        f"<tr><td>연 변동성 체급 (vs SPY 17.8%)</td><td>{st_eq2['vol']:.1f}% ({vol_ratio_spy:.2f}배)</td><td>QQQ({st_qqq['vol']:.1f}%) 대비 변동성 체급 비교</td></tr>",
    ])

    ablation_items = [
        ("TAA v2.2 원형 (1.0x 무레버리지)", st_base, False),
        ("SmartLev 1.5x Eq (SPY/SSO · QQQ/QLD 반반)", st_eq15, False),
        ("기준: SmartLev Eq2x (SPY→SSO · QQQ→QLD · 10bps)", st_eq2, True),
        ("비용 2배 스트레스 (Eq2x · 편도 20bps)", calc_metrics(res_eq2_c20["net_r"].iloc[oos_slice], res_eq2_c20["one_way_to"].iloc[oos_slice], res_eq2_c20["eff_lev"].iloc[oos_slice]), False),
        ("±5%p 밴드 제거 (Eq2x · 매월 전량 교체)", calc_metrics(res_eq2_nb["net_r"].iloc[oos_slice], res_eq2_nb["one_way_to"].iloc[oos_slice], res_eq2_nb["eff_lev"].iloc[oos_slice]), False),
        ("SmartLev Multi 1.5x (+GLD/UGL · TLT/UBT 반반)", calc_metrics(res_m15["net_r"].iloc[oos_slice], res_m15["one_way_to"].iloc[oos_slice], res_m15["eff_lev"].iloc[oos_slice]), False),
        ("SmartLev Multi 2x (+GLD→UGL · TLT→UBT)", st_m2, False),
        ("과레버리지 경고: 3x Eq (SPY→UPRO · QQQ→TQQQ)", calc_metrics(r_eq3, res_eq3["one_way_to"].iloc[oos_slice], res_eq3["eff_lev"].iloc[oos_slice]), False),
        ("비교: QLD 단순보유 (나스닥 2배 존버)", st_qld, False),
    ]
    ablation_rows = []
    for lbl, st, is_base in ablation_items:
        cls = " class='hl'" if is_base else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.85 else "warn")
        to_str = f"{st['ann_to']:.0f}%" if st["ann_to"] > 0 else "-"
        ablation_rows.append(
            f"<tr{cls}><td>{lbl}</td><td>{st['cagr']:+.2f}%</td><td class='{sh_cls}'>{st['sharpe']:.2f}</td>"
            f"<td>{st['mdd']:.1f}%</td><td>{st['avg_lev']:.2f}x</td><td>{to_str}</td></tr>"
        )

    yr_df = pd.DataFrame({
        "eq2": r_eq2, "m2": r_m2, "base": r_base, "sso": r_sso, "spy": r_spy, "qqq": r_qqq,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(10).iterrows():
        yr_lbl = str(dt_y.year) + (" (YTD)" if dt_y.year == close_df.index[-1].year else "")
        cells = []
        for col in ("eq2", "m2", "base", "sso", "spy", "qqq"):
            v = float(row_y[col])
            cc = "pos" if v > 0 else ("danger" if v < 0 else "")
            cells.append(f"<td class='{cc}'>{v:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_lbl}</b></td>{''.join(cells)}</tr>")

    if len(r_eq2) > 756 + 126:
        sh_e = float((r_eq2.iloc[:-756].mean() / r_eq2.iloc[:-756].std()) * np.sqrt(252.0))
        sh_r = float((r_eq2.iloc[-756:].mean() / r_eq2.iloc[-756:].std()) * np.sqrt(252.0))
        consistency_note = (
            f"* SmartLev Eq2x 기간 일관성: 이전 OOS 샤프 <b>{sh_e:.2f}</b> vs 최근 3년 샤프 <b>{sh_r:.2f}</b> | "
            f"현재 낙폭 지속: {st_eq2['cur_dd_days']}거래일 (Multi 2x: {st_m2['cur_dd_days']}거래일)"
        )
    else:
        consistency_note = f"* SmartLev Eq2x 현재 낙폭 지속: {st_eq2['cur_dd_days']}거래일"

    eq_df = pd.DataFrame({
        "eq2": st_eq2["equity"] * 100.0,
        "m2": st_m2["equity"] * 100.0,
        "eq15": st_eq15["equity"] * 100.0,
        "sso": st_sso["equity"] * 100.0,
        "base": st_base["equity"] * 100.0,
        "qqq": st_qqq["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()
    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "eq2": [round(float(x), 2) for x in eq_df["eq2"]],
        "m2": [round(float(x), 2) for x in eq_df["m2"]],
        "eq15": [round(float(x), 2) for x in eq_df["eq15"]],
        "sso": [round(float(x), 2) for x in eq_df["sso"]],
        "base": [round(float(x), 2) for x in eq_df["base"]],
        "qqq": [round(float(x), 2) for x in eq_df["qqq"]],
        "spy": [round(float(x), 2) for x in eq_df["spy"]],
    }

    oos_period = f"{close_df.index[oos_s].strftime('%Y-%m-%d')} ~ {live_date}"
    html = (
        HTML_TEMPLATE
        .replace("__OOS_PERIOD__", oos_period)
        .replace("__REBAL_DATE__", last_rebal["sig_date"])
        .replace("__LIVE_DATE__", live_date)
        .replace("__NOW_STR__", now_str)
        .replace("__DIAG_BADGES__", diag_badges)
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__REGIME_BADGE__", regime_badge)
        .replace("__WEIGHT_BARS__", "".join(weight_bars))
        .replace("__SUB_ROWS__", "".join(sub_rows))
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__MAP_ROWS__", "".join(map_rows))
        .replace("__SHY_BENCH_NOTE__", shy_bench_note)
        .replace("__MODE_PREVIEW_ROWS__", mode_preview_rows)
        .replace("__KELLY_ROWS__", kelly_rows)
        .replace("__ABLATION_ROWS__", "".join(ablation_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CONSISTENCY_NOTE__", consistency_note)
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    out_path = Path("docs/quant_factor_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated {out_path} (SmartLev {MODEL_VERSION}) | LookAhead={la['passed']} | "
        f"Eq2x CAGR={st_eq2['cagr']:+.2f}% Sharpe={st_eq2['sharpe']:.2f} MDD={st_eq2['mdd']:.1f}% AvgLev={st_eq2['avg_lev']:.2f}x | "
        f"Multi2x CAGR={st_m2['cagr']:+.2f}% Sharpe={st_m2['sharpe']:.2f} MDD={st_m2['mdd']:.1f}% | "
        f"HalfKelly={half_k:.2f}x"
    )


if __name__ == "__main__":
    main()
