import bisect
import csv
import io
import json
import logging
import re
import urllib.request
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

# 공개 시점별(Point-in-Time) 지수 편입·편출 CSV (thuningxu/sp500nq100 우선, fja05680 폴백)
SP500_PIT_URLS = [
    "https://raw.githubusercontent.com/thuningxu/sp500nq100/main/sp500_components_history.csv",
    "https://raw.githubusercontent.com/thuningxu/sp500nq100/master/sp500_components_history.csv",
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv",
]
NQ100_PIT_URLS = [
    "https://raw.githubusercontent.com/thuningxu/sp500nq100/main/nasdaq100_components_history.csv",
    "https://raw.githubusercontent.com/thuningxu/sp500nq100/master/nasdaq100_components_history.csv",
]

# 동일 기업 순수 티커명 변경 매핑 (구 티커가 yfinance에 없을 때만 신 티커로 연결)
TICKER_RENAMES = {
    "FB": "META",
    "PCLN": "BKNG",
    "BK": "BNY",
    "ANTM": "ELV",
    "UTX": "RTX",
    "WLTW": "WTW",
    "KFT": "MDLZ",
    "HANS": "MNST",
    "CTRP": "TCOM",
    "COG": "CTRA",
    "PKI": "RVTY",
    "RE": "EG",
    "FLT": "CPAY",
    "TMK": "GL",
    "BBT": "TFC",
    "SYMC": "GEN",
    "JEC": "J",
    "FBHS": "FBIN",
    "ABC": "COR",
    "PEAK": "DOC",
    "FI": "FISV",
    "FISV": "FI",
}

# 동일 기업 복수 의결권 중복 제거 (후자 존재 시 전자 제외)
DUPLICATE_CLASS_DROP = {
    "GOOG": "GOOGL",
    "FOX": "FOXA",
    "NWS": "NWSA",
    "DISCK": "DISCA",
    "UA": "UAA",
}

SECTOR_KR_MAP = {
    "Technology": "IT",
    "Healthcare": "헬스케어",
    "Energy": "에너지",
    "Financial Services": "금융",
    "Consumer Defensive": "필수소비",
    "Consumer Cyclical": "경기소비",
    "Industrials": "산업재",
    "Communication Services": "통신",
    "Utilities": "유틸리티",
    "Basic Materials": "소재",
    "Real Estate": "리츠",
}

TAA_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
SAFE_ASSET = "SHY"
BENCH_ASSETS = list(dict.fromkeys(TAA_RISK_ASSETS + [SAFE_ASSET]))

TAA_CANDIDATES = {
    "Fast_Top2": ((21, 63, 126), 2),
    "Fast_Top3": ((21, 63, 126), 3),
    "Bal_Top2": ((63, 126, 189), 2),
    "Bal_Top3": ((63, 126, 189), 3),
    "Slow_Top2": ((63, 126, 252), 2),
    "Slow_Top3": ((63, 126, 252), 3),
}

MODEL_VERSION = "v2.0-PIT"
PRIMARY_MODEL_NAME = "US_Factor_SP500_PIT"
WARMUP_DAYS = 252
TOP_K = 10
BUFFER_RANK = 25
BEAR_EXPOSURE = 1.00
WEIGHT_MODE = "inv_vol"
COST_BPS = 15.0
LOOKAHEAD_CUTOFF = 60
VALIDATION_MONTHS = 6


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def normalize_ticker(sym: str) -> str:
    s = sym.strip().upper()
    s = re.sub(r"-\d{6}$", "", s)  # 구형 fja05680 형식 (예: AAL-199702) 정리
    s = s.replace(".", "-")        # BRK.B -> BRK-B
    return s


def load_pit_snapshots(urls: list[str], label: str) -> tuple[list[tuple[pd.Timestamp, list[str]]], str]:
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw_text = resp.read().decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(raw_text))
            rows: list[tuple[pd.Timestamp, list[str]]] = []
            for r in reader:
                dt_str = (r.get("date") or r.get("Date") or "").strip()
                t_str = (r.get("tickers") or r.get("Tickers") or "").strip()
                if not dt_str or not t_str:
                    continue
                dt = pd.Timestamp(dt_str).normalize()
                syms = sorted({normalize_ticker(x) for x in t_str.split(",") if x.strip()})
                if syms:
                    rows.append((dt, syms))
            if rows:
                rows.sort(key=lambda x: x[0])
                src_name = url.split("raw.githubusercontent.com/")[1].split("/")[0] if "raw.githubusercontent.com/" in url else label
                return rows, src_name
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to load {label} PIT CSV from all URLs: {last_err}")


def collect_window_tickers(
    snapshots: list[tuple[pd.Timestamp, list[str]]],
    start_cutoff: pd.Timestamp,
) -> set[str]:
    dates = [d for d, _ in snapshots]
    idx0 = max(0, bisect.bisect_right(dates, start_cutoff) - 1)
    syms: set[str] = set()
    for _, members in snapshots[idx0:]:
        for m in members:
            syms.add(m)
            if m in TICKER_RENAMES:
                syms.add(TICKER_RENAMES[m])
    return syms


def get_pit_members_resolved(
    snapshots: list[tuple[pd.Timestamp, list[str]]],
    snap_dates: list[pd.Timestamp],
    target_dt: pd.Timestamp,
    valid_col_set: set[str],
) -> tuple[list[str], int, int]:
    """시점 target_dt 이하 가장 최근 스냅샷의 실제 구성종목 반환 (엄격 인과)."""
    pos = bisect.bisect_right(snap_dates, target_dt) - 1
    if pos < 0:
        pos = 0
    raw_members = snapshots[pos][1]

    resolved_raw: list[str] = []
    for m in raw_members:
        if m in valid_col_set:
            resolved_raw.append(m)
        elif m in TICKER_RENAMES and TICKER_RENAMES[m] in valid_col_set:
            resolved_raw.append(TICKER_RENAMES[m])

    # 동일 기업 중복 클래스 정리
    raw_dedup_set = set(raw_members)
    raw_unique_cnt = sum(1 for m in raw_dedup_set if not (m in DUPLICATE_CLASS_DROP and DUPLICATE_CLASS_DROP[m] in raw_dedup_set))

    res_set = set(resolved_raw)
    final_members = sorted(
        m for m in res_set
        if not (m in DUPLICATE_CLASS_DROP and DUPLICATE_CLASS_DROP[m] in res_set)
    )
    return final_members, raw_unique_cnt, len(final_members)


def fetch_close_panel_pit(all_tickers: list[str], period: str = "12y", chunk_size: int = 80) -> tuple[pd.DataFrame, list[str]]:
    """벤치마크 + PIT 유니버스 전 종목 배치 다운로드 (SPY 거래일 달력 기준 정렬)."""
    closed, today_us = is_us_closed()

    # 1) 벤치마크 먼저 다운로드해 마스터 거래일 달력 확정
    b_raw = yf.download(tickers=BENCH_ASSETS, period=period, auto_adjust=True, threads=True, progress=False)
    if b_raw is None or b_raw.empty or not isinstance(b_raw.columns, pd.MultiIndex):
        raise RuntimeError("Failed to download benchmark assets")

    b_close = b_raw["Close"].copy()
    if b_close.index.tz is not None:
        b_close.index = b_close.index.tz_localize(None)
    b_close.index = b_close.index.normalize()
    b_close = b_close[~b_close.index.duplicated(keep="last")].sort_index()
    if not closed:
        b_close = b_close[b_close.index.date < today_us]

    if "SPY" not in b_close.columns or SAFE_ASSET not in b_close.columns:
        raise RuntimeError("Missing SPY or SHY in benchmark panel")

    master_idx = b_close["SPY"].replace(0, np.nan).dropna().index
    b_close = b_close.reindex(master_idx).replace(0, np.nan)[BENCH_ASSETS].ffill().bfill()

    # 2) 개별주 분할 배치 다운로드
    stock_only = sorted({t for t in all_tickers if t not in BENCH_ASSETS})
    frames = [b_close]
    for k in range(0, len(stock_only), chunk_size):
        batch = stock_only[k : k + chunk_size]
        if not batch:
            continue
        try:
            raw = yf.download(tickers=batch, period=period, auto_adjust=True, threads=True, progress=False)
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                c_df = raw["Close"].copy()
            else:
                if "Close" not in raw.columns:
                    continue
                c_df = raw[["Close"]].rename(columns={"Close": batch[0]})
            if c_df.index.tz is not None:
                c_df.index = c_df.index.tz_localize(None)
            c_df.index = c_df.index.normalize()
            c_df = c_df[~c_df.index.duplicated(keep="last")].reindex(master_idx).replace(0, np.nan)
            keep_c = [c for c in c_df.columns if int(c_df[c].notna().sum()) >= 30]
            if keep_c:
                frames.append(c_df[keep_c])
        except Exception:
            continue

    close_df = pd.concat(frames, axis=1)
    close_df = close_df.loc[:, ~close_df.columns.duplicated(keep="first")].copy()
    valid_stocks = [c for c in close_df.columns if c not in BENCH_ASSETS]
    if len(valid_stocks) < 50:
        raise RuntimeError(f"Too few valid stocks downloaded: {len(valid_stocks)}")

    return close_df, valid_stocks


def zscore_winsor(s: pd.Series, cap: float = 3.0) -> pd.Series:
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 5 or float(s.std()) <= 1e-12:
        return pd.Series(0.0, index=s.index)
    return ((s - float(s.mean())) / float(s.std())).clip(-cap, cap)


def score_stocks_at(
    price_mat: np.ndarray,
    ret_mat: np.ndarray,
    allowed_pairs: list[tuple[str, int]],
    idx_i: int,
    mom_mode: str = "composite",
) -> tuple[pd.Series, dict[str, dict[str, float]]]:
    """시점 idx_i에 실제 지수 구성종목(allowed_pairs)만 대상으로 팩터 점수 산출."""
    if idx_i < 252 or not allowed_pairs:
        return pd.Series(dtype=float), {}

    p_now = price_mat[idx_i]
    p_21 = price_mat[idx_i - 21]
    p_126 = price_mat[idx_i - 126]
    p_252 = price_mat[idx_i - 252]
    r_win = ret_mat[idx_i - 125 : idx_i + 1]

    m12_1: dict[str, float] = {}
    m6_1: dict[str, float] = {}
    ra12_1: dict[str, float] = {}
    vol126: dict[str, float] = {}
    raw_info: dict[str, dict[str, float]] = {}

    for sym, j in allowed_pairs:
        if not (
            np.isfinite(p_now[j]) and np.isfinite(p_21[j])
            and np.isfinite(p_126[j]) and np.isfinite(p_252[j])
            and p_21[j] > 0 and p_126[j] > 0 and p_252[j] > 0
        ):
            continue
        col_r = r_win[:, j]
        finite_r = col_r[np.isfinite(col_r)]
        if len(finite_r) < 100:
            continue
        v = float(np.std(finite_r, ddof=1) * np.sqrt(252.0))
        if not np.isfinite(v) or v <= 1e-4:
            continue

        mom12 = float(p_21[j] / p_252[j] - 1.0)
        mom6 = float(p_21[j] / p_126[j] - 1.0)
        ret1m = float(p_now[j] / p_21[j] - 1.0)
        risk_adj = mom12 / v

        m12_1[sym] = mom12
        m6_1[sym] = mom6
        ra12_1[sym] = risk_adj
        vol126[sym] = v
        raw_info[sym] = {
            "mom_12_1": mom12 * 100.0,
            "mom_6_1": mom6 * 100.0,
            "ret_1m": ret1m * 100.0,
            "vol_126": v * 100.0,
            "risk_adj": risk_adj,
        }

    if len(m12_1) < 10:
        return pd.Series(dtype=float), raw_info

    z12 = zscore_winsor(pd.Series(m12_1))
    z6 = zscore_winsor(pd.Series(m6_1))
    zra = zscore_winsor(pd.Series(ra12_1))
    zlv = zscore_winsor(-pd.Series(vol126))

    common = z12.index.intersection(z6.index).intersection(zra.index).intersection(zlv.index)
    if mom_mode == "mom_pure":
        score = 0.50 * z12.loc[common] + 0.50 * z6.loc[common]
    elif mom_mode == "mom_riskadj":
        score = 0.60 * zra.loc[common] + 0.40 * z6.loc[common]
    elif mom_mode == "mom_lowvol":
        score = 0.65 * (0.55 * z12.loc[common] + 0.45 * z6.loc[common]) + 0.35 * zlv.loc[common]
    else:
        score = 0.40 * z12.loc[common] + 0.30 * z6.loc[common] + 0.30 * zra.loc[common]

    return score.sort_values(ascending=False), raw_info


def select_with_buffer(
    score_series: pd.Series,
    prev_held: list[str],
    top_k: int,
    buffer_rank: int,
) -> tuple[list[str], dict[str, int]]:
    if score_series.empty:
        return [], {}
    rank_map = {sym: idx + 1 for idx, sym in enumerate(score_series.index)}
    # 지수 퇴출 종목은 score_series에 없으므로 자동으로 매도(탈락)됨
    keep = [s for s in prev_held if (s in rank_map and rank_map[s] <= buffer_rank)]
    keep.sort(key=lambda s: rank_map[s])
    selected = keep[:top_k]
    if len(selected) < top_k:
        for s in score_series.index:
            if s not in selected:
                selected.append(s)
            if len(selected) == top_k:
                break
    return selected, rank_map


def build_weights_for_date(
    selected: list[str],
    col_to_idx: dict[str, int],
    ret_mat: np.ndarray,
    idx_i: int,
    risk_budget: float,
    weight_mode: str = WEIGHT_MODE,
) -> dict[str, float]:
    w: dict[str, float] = {}
    if not selected or risk_budget <= 0.0:
        w[SAFE_ASSET] = 1.0
        return w

    if weight_mode == "inv_vol":
        inv_vs = {}
        r_win = ret_mat[idx_i - 59 : idx_i + 1]
        for s in selected:
            j = col_to_idx[s]
            col_r = r_win[:, j]
            fr = col_r[np.isfinite(col_r)]
            v = float(np.std(fr, ddof=1)) if len(fr) >= 30 else 0.02
            inv_vs[s] = 1.0 / max(v, 0.005)
        tot_inv = sum(inv_vs.values())
        for s in selected:
            w[s] = float(risk_budget * inv_vs[s] / tot_inv)
    else:
        eq = risk_budget / len(selected)
        for s in selected:
            w[s] = float(eq)

    shy_w = max(0.0, 1.0 - risk_budget)
    if shy_w > 1e-9:
        w[SAFE_ASSET] = shy_w
    return w


def run_factor_engine(
    close_df: pd.DataFrame,
    valid_stocks: list[str],
    pit_snapshots: list[tuple[pd.Timestamp, list[str]]],
    mom_mode: str = "composite",
    top_k: int = TOP_K,
    buffer_rank: int = BUFFER_RANK,
    bear_exposure: float = BEAR_EXPOSURE,
    weight_mode: str = WEIGHT_MODE,
    cost_bps: float = COST_BPS,
) -> dict:
    cols = valid_stocks + [SAFE_ASSET]
    col_to_idx = {s: j for j, s in enumerate(valid_stocks)}
    valid_set = set(valid_stocks)
    snap_dates = [d for d, _ in pit_snapshots]

    px_stocks = close_df[valid_stocks].values.astype(float)
    ret_stocks = close_df[valid_stocks].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).values.astype(float)

    spy_px = close_df["SPY"]
    spy_sma200 = spy_px.rolling(200).mean()

    idx = close_df.index
    n = len(idx)
    rebal_indices = [
        i for i in range(WARMUP_DAYS, n - 2)
        if idx[i].month != idx[i + 1].month
    ]
    if not rebal_indices:
        raise RuntimeError("No rebalance dates found after warmup")

    exec_map: dict[int, dict[str, float]] = {}
    rebal_records: list[dict] = []
    cov_ratios: list[float] = []
    prev_held: list[str] = []

    for i in rebal_indices:
        members, raw_cnt, res_cnt = get_pit_members_resolved(pit_snapshots, snap_dates, idx[i], valid_set)
        allowed_pairs = [(m, col_to_idx[m]) for m in members]
        scores, _ = score_stocks_at(px_stocks, ret_stocks, allowed_pairs, i, mom_mode=mom_mode)
        if raw_cnt > 0:
            cov_ratios.append(len(scores) / raw_cnt * 100.0)

        selected, _ = select_with_buffer(scores, prev_held, top_k=top_k, buffer_rank=buffer_rank)
        regime_ok = bool(np.isfinite(spy_sma200.iloc[i]) and spy_px.iloc[i] > spy_sma200.iloc[i])
        risk_budget = 1.0 if regime_ok else bear_exposure
        w_map = build_weights_for_date(
            selected, col_to_idx, ret_stocks, i,
            risk_budget=risk_budget, weight_mode=weight_mode,
        )
        exec_map[i + 1] = w_map
        rebal_records.append({
            "sig_idx": i,
            "exec_idx": i + 1,
            "sig_date": idx[i].strftime("%Y-%m-%d"),
            "exec_date": idx[i + 1].strftime("%Y-%m-%d"),
            "selected": list(selected),
            "weights": dict(w_map),
            "regime_ok": regime_ok,
            "pit_total": raw_cnt,
            "pit_scored": len(scores),
        })
        prev_held = selected

    ret_all = close_df[cols].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(float)
    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)

    col_idx = {c: k for k, c in enumerate(cols)}
    w = np.zeros(len(cols), dtype=float)
    w[col_idx[SAFE_ASSET]] = 1.0

    for t in range(1, n):
        r_t = ret_all[t]
        gross_r = float(np.dot(w, r_t))
        w_after = w * (1.0 + r_t)
        denom = w_after.sum()
        if denom > 0:
            w = w_after / denom

        cost = 0.0
        if t in exec_map:
            target = np.zeros(len(cols), dtype=float)
            for sym, wt in exec_map[t].items():
                if sym in col_idx:
                    target[col_idx[sym]] = wt
            traded = float(np.abs(target - w).sum())
            cost = traded * (cost_bps / 10000.0)
            one_way_to[t] = traded / 2.0
            w = target

        net_rets[t] = gross_r - cost

    # 실시간 프리뷰 (최신 종가 기준 PIT 멤버)
    last_i = n - 1
    live_members, live_raw_cnt, _ = get_pit_members_resolved(pit_snapshots, snap_dates, idx[last_i], valid_set)
    live_pairs = [(m, col_to_idx[m]) for m in live_members]
    live_scores, live_raw = score_stocks_at(px_stocks, ret_stocks, live_pairs, last_i, mom_mode=mom_mode)
    live_prev_held = rebal_records[-1]["selected"]
    live_selected, live_ranks = select_with_buffer(live_scores, live_prev_held, top_k=top_k, buffer_rank=buffer_rank)
    live_regime_ok = bool(np.isfinite(spy_sma200.iloc[last_i]) and spy_px.iloc[last_i] > spy_sma200.iloc[last_i])
    live_risk_budget = 1.0 if live_regime_ok else bear_exposure
    live_weights = build_weights_for_date(
        live_selected, col_to_idx, ret_stocks, last_i,
        risk_budget=live_risk_budget, weight_mode=weight_mode,
    )

    cov_info = {
        "first_pct": cov_ratios[0] if cov_ratios else 0.0,
        "avg_pct": float(np.mean(cov_ratios)) if cov_ratios else 0.0,
        "latest_pct": (len(live_scores) / live_raw_cnt * 100.0) if live_raw_cnt > 0 else 0.0,
        "live_scored": len(live_scores),
        "live_total": live_raw_cnt,
    }

    return {
        "net_r": pd.Series(net_rets, index=idx),
        "one_way_to": pd.Series(one_way_to, index=idx),
        "exec_map": exec_map,
        "rebal_records": rebal_records,
        "oos_start": rebal_indices[0] + 1,
        "live_scores": live_scores,
        "live_raw": live_raw,
        "live_ranks": live_ranks,
        "live_prev_held": live_prev_held,
        "live_selected": live_selected,
        "live_weights": live_weights,
        "live_regime_ok": live_regime_ok,
        "spy_vs_sma200": float((spy_px.iloc[last_i] / spy_sma200.iloc[last_i] - 1.0) * 100.0),
        "cov": cov_info,
    }


def compute_taa_v22_reference(close_df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    cols = TAA_RISK_ASSETS + [SAFE_ASSET]
    px = close_df[cols]
    daily_ret = px.pct_change(fill_method=None).fillna(0.0)
    rebal_indices = [
        i for i in range(WARMUP_DAYS, len(px) - 2)
        if px.index[i].month != px.index[i + 1].month
    ]
    exec_map = {}
    for i in rebal_indices:
        px_h = px.iloc[: i + 1]
        cand_ws = []
        for lbs, top_k in TAA_CANDIDATES.values():
            mom = {
                sym: float(np.mean([px_h[sym].iloc[-1] / px_h[sym].iloc[-1 - lb] - 1.0 for lb in lbs]))
                for sym in cols
            }
            ranked = sorted(TAA_RISK_ASSETS, key=lambda x: mom[x], reverse=True)[:top_k]
            passed = [s for s in ranked if mom[s] > mom[SAFE_ASSET]]
            w = {s: 0.0 for s in cols}
            w[SAFE_ASSET] = (top_k - len(passed)) / top_k
            if passed:
                vols = px_h[passed].pct_change(fill_method=None).iloc[-60:].std().replace(0, np.nan).fillna(0.01)
                inv_v = 1.0 / vols
                rb = len(passed) / top_k
                for s in passed:
                    w[s] = float(rb * inv_v[s] / inv_v.sum())
            cand_ws.append(w)
        avg_w = {s: float(np.mean([cw[s] for cw in cand_ws])) for s in cols}
        tot = sum(avg_w.values())
        exec_map[i + 1] = {k: v / tot for k, v in avg_w.items()} if tot > 0 else avg_w

    n = len(daily_ret)
    ret_mat = daily_ret[cols].values
    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)
    w = np.zeros(len(cols), dtype=float)
    w[cols.index(SAFE_ASSET)] = 1.0

    for t in range(1, n):
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t))
        w_after = w * (1.0 + r_t)
        if w_after.sum() > 0:
            w = w_after / w_after.sum()
        cost = 0.0
        if t in exec_map:
            target = np.array([exec_map[t][c] for c in cols], dtype=float)
            diff = np.abs(target - w)
            if np.all(diff < 0.05):
                eff_target = w.copy()
            else:
                moved = diff >= 0.05
                eff_target = w.copy()
                avail = 1.0 - float(w[~moved].sum())
                m_sum = float(target[moved].sum())
                if m_sum > 0.0 and avail >= 0.0:
                    eff_target[moved] = target[moved] * (avail / m_sum)
                else:
                    eff_target = target.copy()
            traded = float(np.abs(eff_target - w).sum())
            cost = traded * (10.0 / 10000.0)
            one_way_to[t] = traded / 2.0
            w = eff_target
        net_rets[t] = gross_r - cost

    return pd.Series(net_rets, index=px.index), pd.Series(one_way_to, index=px.index)


def combine_monthly(r_a: pd.Series, r_b: pd.Series, w_a: float, w_b: float) -> pd.Series:
    idx = r_a.index
    out = np.zeros(len(idx), dtype=float)
    wa, wb = w_a, w_b
    for t in range(len(idx)):
        ra, rb = float(r_a.iloc[t]), float(r_b.iloc[t])
        out[t] = wa * ra + wb * rb
        na, nb = wa * (1.0 + ra), wb * (1.0 + rb)
        if na + nb > 0:
            wa, wb = na / (na + nb), nb / (na + nb)
        if t + 1 < len(idx) and idx[t].month != idx[t + 1].month:
            wa, wb = w_a, w_b
    return pd.Series(out, index=idx)


def verify_no_lookahead(
    close_df: pd.DataFrame,
    valid_stocks: list[str],
    pit_snapshots: list[tuple[pd.Timestamp, list[str]]],
    full_res: dict,
    cutoff: int = LOOKAHEAD_CUTOFF,
) -> dict:
    if len(close_df) <= WARMUP_DAYS + cutoff + 40:
        return {"passed": False, "detail": "데이터 부족"}

    close_trunc = close_df.iloc[:-cutoff].copy()
    trunc_end_dt = close_trunc.index[-1]
    snaps_trunc = [(d, m) for d, m in pit_snapshots if d <= trunc_end_dt] or [pit_snapshots[0]]
    trunc_res = run_factor_engine(close_trunc, valid_stocks, snaps_trunc)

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
    syms_ok = [s for s in syms if s in close_df.columns]
    rets = close_df[syms_ok].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    std = rets.std().replace(0, np.nan)
    z = (rets - rets.mean()) / std
    recent = z.iloc[-recent_days:]
    hits = []
    for sym in syms_ok:
        s = recent[sym].dropna()
        extreme = s[s.abs() > z_thresh]
        if not extreme.empty:
            worst_dt = extreme.abs().idxmax()
            hits.append(f"{sym}({worst_dt.strftime('%m-%d')}:{extreme.loc[worst_dt]:+.1f}σ)")
    return {"clean": len(hits) == 0, "count": len(hits), "hits": hits[:4]}


def fetch_live_fundamentals(tickers: list[str]) -> dict[str, dict]:
    """라이브 Top 25 + 보유종목 전용 펀더멘털 & 섹터 조회 (백테스트 미사용)."""
    out: dict[str, dict] = {}
    for sym in tickers:
        try:
            info = yf.Ticker(sym).info or {}
            roe = info.get("returnOnEquity")
            opm = info.get("operatingMargins")
            fpe = info.get("forwardPE") or info.get("trailingPE")
            de = info.get("debtToEquity")
            raw_sec = info.get("sector") or ""
            sec_kr = SECTOR_KR_MAP.get(raw_sec, raw_sec[:4] if raw_sec else "기타")
            out[sym] = {
                "sector": sec_kr,
                "roe": f"{roe * 100:.0f}%" if isinstance(roe, (int, float)) and np.isfinite(roe) else "-",
                "opm": f"{opm * 100:.0f}%" if isinstance(opm, (int, float)) and np.isfinite(opm) else "-",
                "fpe": f"{fpe:.1f}" if isinstance(fpe, (int, float)) and 0 < fpe < 500 else "-",
                "de": f"{de:.0f}%" if isinstance(de, (int, float)) and np.isfinite(de) else "-",
                "warn": bool((isinstance(roe, (int, float)) and roe < 0) or (isinstance(opm, (int, float)) and opm < 0)),
            }
        except Exception:
            out[sym] = {"sector": "기타", "roe": "-", "opm": "-", "fpe": "-", "de": "-", "warn": False}
    return out


def calc_mdd_duration(eq: pd.Series) -> tuple[int, int]:
    if len(eq) == 0:
        return 0, 0
    hwm = eq.cummax().values
    vals = eq.values
    max_dur = 0
    cur_dur = 0
    for val, peak in zip(vals, hwm):
        if val >= peak - 1e-12:
            cur_dur = 0
        else:
            cur_dur += 1
            if cur_dur > max_dur:
                max_dur = cur_dur
    return int(max_dur), int(cur_dur)


def calc_metrics(r: pd.Series, to: pd.Series | None = None) -> dict:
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


def update_factor_signal_log(
    log_path: Path,
    close_df: pd.DataFrame,
    last_rebal: dict,
    now_str: str,
) -> tuple[pd.DataFrame, dict]:
    cols = [
        "signal_date", "model", "regime", "target_weights", "entry_date", "eval_date",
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
            "regime": "SPY>200d" if last_rebal["regime_ok"] else "SPY≤200d",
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
<title>Quant Factor v2.0 (PIT) — 미국 개별주 S&P500 시점별 편입·편출 반영</title>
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
  .w-row { display: flex; align-items: center; gap: 6px; margin: 2.5px 0; font-size: 10px; }
  .w-name { width: 128px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #ffa657; border-radius: 4px; }
  .w-val { width: 42px; text-align: right; font-family: ui-monospace, Menlo, monospace; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 9.8px; }
  th, td { padding: 2px 5px; border-bottom: 1px solid #2a2a2a; text-align: left; font-variant-numeric: tabular-nums; line-height: 1.32; }
  th { color: #8b949e; font-weight: 600; }
  tr.hl { background: #271e15; }
  tr.hl2 { background: #16261d; }
  .pos { color: #3fb950; font-weight: 700; }
  .ok { color: #58a6ff; font-weight: 700; }
  .org { color: #ffa657; font-weight: 700; }
  .warn { color: #e3b341; font-weight: 700; }
  .danger { color: #ff7b72; font-weight: 700; }
  .tag-buy { color: #3fb950; font-weight: 700; }
  .tag-keep { color: #58a6ff; font-weight: 700; }
  .tag-sell { color: #ff7b72; font-weight: 700; }
  .tag-wait { color: #8b949e; }
  .clip { max-width: 245px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: #c9d1d9; }
  .sub-note { margin-top: 4px; font-size: 9.3px; color: #8b949e; line-height: 1.35; }
  .chart-box { background: #191919; border: 1px solid #2c2c2c; border-radius: 8px; padding: 5px; height: 135px; margin-top: 5px; }
  @media (max-width: 820px) { .grid-2 { grid-template-columns: 1fr; } .head { padding-right: 0; } }
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <h2>Quant Factor v2.0 (PIT) — 미국 개별주 S&amp;P 500 시점별 편입·편출 반영 (Top 10 · Buffer 25 · 60d InvVol · 15bps)</h2>
    <div class="meta">OOS: __OOS_PERIOD__ | 직전 월말 확정: __REBAL_DATE__ | 기준 종가: __LIVE_DATE__ | PIT 출처: __PIT_SRC__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">1. 실전 요약 · 비중 · 봉인 로그</button>
      <button class="tab-btn" onclick="switchTab('tab-scan', this)">2. Top 25 스캐너 · 펀더멘털</button>
      <button class="tab-btn" onclick="switchTab('tab-val', this)">3. PIT 거품 검증 · Ablation · 연도별</button>
    </div>
  </div>

  <!-- TAB 1 -->
  <div id="tab-live" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">1. 시점별(PIT) 백테스트 성과 비교 (S&amp;P 500 · Nasdaq-100 편입·편출 반영 vs Static 편향 대조)</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
          <th>MDD 최대기간</th><th>칼마</th><th>월간 승률</th><th>연 변동성</th><th>연 회전율</th>
        </tr>
      </thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>

    <div class="chart-box"><canvas id="eqChart"></canvas></div>

    <div class="grid-2" style="margin-top: 6px;">
      <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span style="font-size:11px; font-weight:700;">2. 실시간 목표 비중 미리보기 (S&amp;P 500 · 60d InvVol)</span>
          <span class="badge">__REGIME_BADGE__</span>
        </div>
        __WEIGHT_BARS__
        <div class="sub-note">__SECTOR_NOTE__</div>
      </div>

      <div class="panel">
        <div style="font-size:11px; font-weight:700; margin-bottom:4px;">3. 6개월 실시간 봉인 검증 현황 &amp; 월말 교체 요약</div>
        <table>
          <thead><tr><th>항목</th><th>현재 수치</th><th>기준 · 해석</th></tr></thead>
          <tbody>__SUB_ROWS__</tbody>
        </table>
        <div class="sub-note">__PIT_NOTE__</div>
      </div>
    </div>

    <div class="section-title">4. 월말 실전 봉인 로그 (6개월 페이퍼 검증용 · quant_factor_signals_log.csv · 최근 6건)</div>
    <table>
      <thead>
        <tr>
          <th>시그널일</th><th>모델</th><th>시장참고</th><th>봉인 목표 비중</th><th>진입일</th><th>평가일</th>
          <th>모델</th><th>SPY</th><th>QQQ</th><th>vs SPY</th><th>상태</th>
        </tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <!-- TAB 2 -->
  <div id="tab-scan" class="tab-pane">
    <div class="section-title" style="margin-top:2px;">S&amp;P 500 팩터 랭킹 Top 25 스캐너 (기준 종가: __LIVE_DATE__ · 펀더멘털은 실전 육안 점검용 · 백테스트 미사용)</div>
    <table>
      <thead>
        <tr>
          <th>순위</th><th>티커</th><th>섹터</th><th>팩터점수</th><th>12-1M</th><th>6-1M</th>
          <th>6M변동성</th><th>목표비중</th><th>ROE</th><th>OPM</th><th>PER</th><th>D/E</th><th>상태</th>
        </tr>
      </thead>
      <tbody>__SCAN_ROWS__</tbody>
    </table>
    <div class="sub-note">* <b>PIT 유니버스 적용:</b> 오늘 시점 실제 S&amp;P 500 구성종목(__LIVE_SCORED__/__LIVE_TOTAL__종 유효)을 대상으로 채점하며, 붉은색 ROE/OPM은 적자 경고입니다.</div>
  </div>

  <!-- TAB 3 -->
  <div id="tab-val" class="tab-pane">
    <div class="grid-2" style="margin-top: 2px;">
      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">A. 편입 편향 거품 측정 (PIT vs Static) &amp; TAA 합산 시너지</div>
        <table>
          <thead><tr><th>진단 항목</th><th>측정 수치</th><th>해석</th></tr></thead>
          <tbody>__SYNERGY_ROWS__</tbody>
        </table>
      </div>

      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">B. 레이어 제거(Ablation) · 파라미터·비용 스트레스 (모두 PIT 기준)</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>MDD 기간</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="panel" style="margin-top: 8px;">
      <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">C. 연도별 수익률 비교 (S&amp;P500 PIT vs Static vs Nasdaq-100 PIT vs 벤치마크)</div>
      <table>
        <thead><tr><th>연도</th><th>S&amp;P500 PIT</th><th>S&amp;P500 Static</th><th>NQ100 PIT</th><th>TAA v2.2</th><th>SPY</th><th>QQQ</th></tr></thead>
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
      { label: 'S&P500 PIT (주력)', data: chartData.fac, borderColor: '#ffa657', borderWidth: 2.2, pointRadius: 0 },
      { label: 'S&P500 Static (편향 대조)', data: chartData.stat, borderColor: '#ff7b72', borderWidth: 1.3, borderDash: [3, 2], pointRadius: 0 },
      { label: 'Nasdaq-100 PIT', data: chartData.nq, borderColor: '#d2a8ff', borderWidth: 1.4, pointRadius: 0 },
      { label: '합산 (TAA 70 + PIT 30)', data: chartData.b70, borderColor: '#3fb950', borderWidth: 1.9, pointRadius: 0 },
      { label: 'QQQ 단순보유', data: chartData.qqq, borderColor: '#bc8cff', borderWidth: 1.1, borderDash: [4, 3], pointRadius: 0 },
      { label: 'SPY 단순보유', data: chartData.spy, borderColor: '#8b949e', borderWidth: 1.0, pointRadius: 0 }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { labels: { color: '#c9d1d9', font: { size: 9.0 }, boxWidth: 10, padding: 5 } },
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
    # 1) 시점별(PIT) S&P 500 & Nasdaq-100 편입·편출 이력 로드
    sp500_snaps, sp_src = load_pit_snapshots(SP500_PIT_URLS, "SP500")
    try:
        nq100_snaps, _ = load_pit_snapshots(NQ100_PIT_URLS, "NQ100")
    except Exception:
        nq100_snaps = []

    cutoff_dt = pd.Timestamp.today().normalize() - pd.DateOffset(years=12, months=6)
    req_tickers = collect_window_tickers(sp500_snaps, cutoff_dt)
    if nq100_snaps:
        req_tickers |= collect_window_tickers(nq100_snaps, cutoff_dt)

    # 2) 벤치마크 + PIT 유니버스 일괄 배치 다운로드
    close_df, valid_stocks = fetch_close_panel_pit(sorted(req_tickers), period="12y", chunk_size=80)
    daily_ret = close_df.pct_change(fill_method=None).fillna(0.0)

    # 3) 주력(S&P 500 PIT) · Static 대조군 · Nasdaq-100 PIT · Ablation 실행
    sp500_static_snaps = [(pd.Timestamp("1990-01-01"), sp500_snaps[-1][1])]

    fac_res = run_factor_engine(
        close_df, valid_stocks, sp500_snaps,
        mom_mode="composite", top_k=TOP_K, buffer_rank=BUFFER_RANK,
        bear_exposure=BEAR_EXPOSURE, weight_mode=WEIGHT_MODE, cost_bps=COST_BPS,
    )
    fac_static = run_factor_engine(
        close_df, valid_stocks, sp500_static_snaps,
        mom_mode="composite", top_k=TOP_K, buffer_rank=BUFFER_RANK,
        bear_exposure=BEAR_EXPOSURE, weight_mode=WEIGHT_MODE, cost_bps=COST_BPS,
    )
    fac_nq = (
        run_factor_engine(
            close_df, valid_stocks, nq100_snaps,
            mom_mode="composite", top_k=TOP_K, buffer_rank=BUFFER_RANK,
            bear_exposure=BEAR_EXPOSURE, weight_mode=WEIGHT_MODE, cost_bps=COST_BPS,
        )
        if nq100_snaps
        else fac_res
    )

    fac_equal = run_factor_engine(close_df, valid_stocks, sp500_snaps, weight_mode="equal", cost_bps=COST_BPS)
    fac_reg50 = run_factor_engine(close_df, valid_stocks, sp500_snaps, bear_exposure=0.50, cost_bps=COST_BPS)
    fac_nobuf = run_factor_engine(close_df, valid_stocks, sp500_snaps, buffer_rank=TOP_K, cost_bps=COST_BPS)
    fac_pure = run_factor_engine(close_df, valid_stocks, sp500_snaps, mom_mode="mom_pure", cost_bps=COST_BPS)
    fac_cost30 = run_factor_engine(close_df, valid_stocks, sp500_snaps, cost_bps=30.0)
    fac_top15 = run_factor_engine(close_df, valid_stocks, sp500_snaps, top_k=15, buffer_rank=30, cost_bps=COST_BPS)

    taa_r, taa_to = compute_taa_v22_reference(close_df)

    oos_s = fac_res["oos_start"]
    oos_slice = slice(oos_s, None)

    fr = fac_res["net_r"].iloc[oos_slice]
    fto = fac_res["one_way_to"].iloc[oos_slice]
    stat_r = fac_static["net_r"].iloc[oos_slice]
    stat_to = fac_static["one_way_to"].iloc[oos_slice]
    nq_r = fac_nq["net_r"].iloc[oos_slice]
    nq_to = fac_nq["one_way_to"].iloc[oos_slice]
    tr = taa_r.iloc[oos_slice]
    tto = taa_to.iloc[oos_slice]
    sr = daily_ret["SPY"].iloc[oos_slice]
    qr = daily_ret["QQQ"].iloc[oos_slice]

    b70_r = combine_monthly(tr, fr, 0.70, 0.30)

    st_fac = calc_metrics(fr, fto)
    st_stat = calc_metrics(stat_r, stat_to)
    st_nq = calc_metrics(nq_r, nq_to)
    st_b70 = calc_metrics(b70_r, 0.70 * tto + 0.30 * fto)
    st_taa = calc_metrics(tr, tto)
    st_spy = calc_metrics(sr)
    st_qqq = calc_metrics(qr)

    # 4) 무결성 진단 (60일 절단 선행편향 검증 + 4σ 이상치)
    la = verify_no_lookahead(close_df, valid_stocks, sp500_snaps, fac_res, cutoff=LOOKAHEAD_CUTOFF)
    out_check = check_outliers(close_df, list(fac_res["live_selected"]) + ["SPY", "QQQ"])

    # 5) 봉인 로그 갱신
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    live_date = close_df.index[-1].strftime("%Y-%m-%d")
    last_rebal = fac_res["rebal_records"][-1]
    log_df, fwd = update_factor_signal_log(Path("quant_factor_signals_log.csv"), close_df, last_rebal, now_str)

    # 6) 상단 진단 배지
    cov = fac_res["cov"]
    la_cls = "ok" if la["passed"] else "danger"
    out_cls = "ok" if out_check["clean"] else "warn"
    out_txt = "보유종목 4σ 이상치: 없음" if out_check["clean"] else f"4σ 이상치 {out_check['count']}건: {', '.join(out_check['hits'][:2])}"
    prog_cls = "ok" if fwd["closed_months"] >= VALIDATION_MONTHS else "blue"
    diag_badges = "".join([
        f"<span class='pill ok'>PIT 편입·편출 반영: 평균 {cov['avg_pct']:.1f}% ({cov['first_pct']:.0f}%→{cov['latest_pct']:.0f}%)</span>",
        "<span class='pill warn'>상폐주 yfinance 누락 잔존</span>",
        f"<span class='pill {la_cls}'>선행편향: {la['detail']}</span>",
        f"<span class='pill {prog_cls}'>6M 검증: {fwd['closed_months']}/{VALIDATION_MONTHS}개월 확정</span>",
        f"<span class='pill {out_cls}'>{out_txt}</span>",
    ])

    # 7) 성과 비교 표
    perf_list = [
        ("Factor v2.0 (S&P 500 PIT · 주력 · InvVol)", st_fac, "hl"),
        ("합산 (TAA 70% + S&P 500 PIT 30%)", st_b70, "hl2"),
        ("Factor Nasdaq-100 PIT (기술집중 비교)", st_nq, ""),
        ("Factor S&P 500 Static (편입편향 미제거 대조)", st_stat, ""),
        ("TAA v2.2 (1호 · 월간 ETF 모멘텀)", st_taa, ""),
        ("QQQ 단순보유 (고성장 비교군)", st_qqq, ""),
        ("SPY 단순보유 (기준 벤치마크)", st_spy, ""),
    ]
    perf_rows = []
    for label, st, rc in perf_list:
        attr = f" class='{rc}'" if rc else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.80 else "warn")
        to_str = f"{st['ann_to']:.0f}%" if st["ann_to"] > 0 else "-"
        perf_rows.append(
            f"<tr{attr}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)</td><td>{st['calmar']:.2f}</td>"
            f"<td>{st['win_rate']:.1f}%</td><td>{st['vol']:.1f}%</td><td>{to_str}</td></tr>"
        )

    # 8) 라이브 펀더멘털 & 섹터 조회 (Top 25 + 현재 보유종목)
    top25_syms = list(fac_res["live_scores"].index[:25])
    query_syms = list(dict.fromkeys(top25_syms + list(fac_res["live_selected"])))
    fund_map = fetch_live_fundamentals(query_syms)

    live_w = fac_res["live_weights"]
    sec_totals: dict[str, float] = {}
    weight_bars = []
    for sym, w_val in sorted(live_w.items(), key=lambda x: (-x[1], x[0])):
        pct = w_val * 100.0
        sec = fund_map.get(sym, {}).get("sector", "기타")
        sec_totals[sec] = sec_totals.get(sec, 0.0) + pct
        lbl = f"{sym} · {sec}"
        weight_bars.append(
            f"<div class='w-row'><span class='w-name'>{lbl}</span>"
            f"<div class='w-bar-bg'><div class='w-bar' style='width:{min(100.0, pct * 4.0):.1f}%'></div></div>"
            f"<span class='w-val'>{pct:.1f}%</span></div>"
        )
    sec_sorted = sorted(sec_totals.items(), key=lambda x: -x[1])
    sec_str = " / ".join(f"{k} {v:.0f}%" for k, v in sec_sorted[:4])
    top_sec_warn = " · <b style='color:#ff7b72'>섹터 쏠림 주의(50%↑)</b>" if (sec_sorted and sec_sorted[0][1] >= 50.0) else ""
    sector_note = f"* 상위 섹터 비중: {sec_str}{top_sec_warn}"
    regime_badge = f"S&P 500 PIT · InvVol (SPY 200d {fac_res['spy_vs_sma200']:+.1f}%)"

    # 9) 6개월 봉인 진행 현황 & 월말 교체 미리보기
    prev_set = set(fac_res["live_prev_held"])
    curr_set = set(fac_res["live_selected"])
    to_buy = sorted(curr_set - prev_set)
    to_sell = sorted(prev_set - curr_set)
    ex_cls = "pos" if fwd["excess_spy_pct"] >= 0 else "danger"
    bias_cagr_diff = st_fac["cagr"] - st_stat["cagr"]
    sub_rows = "".join([
        f"<tr><td><b>봉인 검증 진행</b></td><td class='org'>{fwd['closed_months']} / {VALIDATION_MONTHS}개월 확정</td><td>월말 마감마다 자동 봉인 (총 {fwd['total_months']}건)</td></tr>",
        f"<tr><td>실시간 누적 수익률</td><td class='ok'>{fwd['cum_port_pct']:+.2f}%</td><td>첫 봉인 진입일 이후 복리 누적</td></tr>",
        f"<tr><td>SPY / QQQ 동일기간</td><td>{fwd['cum_spy_pct']:+.2f}% / {fwd['cum_qqq_pct']:+.2f}%</td><td>초과(vs SPY): <span class='{ex_cls}'>{fwd['excess_spy_pct']:+.2f}%p</span></td></tr>",
        f"<tr><td>신규 편입 예상 ({len(to_buy)})</td><td class='tag-buy'>{', '.join(to_buy) if to_buy else '없음'}</td><td>오늘 종가가 월말일 경우</td></tr>",
        f"<tr><td>편출 예상 ({len(to_sell)})</td><td class='tag-sell'>{', '.join(to_sell) if to_sell else '없음'}</td><td>버퍼({BUFFER_RANK}위) 밖 또는 지수 퇴출</td></tr>",
        f"<tr><td>편입편향 거품 제거폭</td><td class='warn'>{bias_cagr_diff:+.2f}%p</td><td>PIT vs Static CAGR 차이</td></tr>",
    ])
    pit_note = (
        f"* <b>PIT 커버리지:</b> 초기({cov['first_pct']:.0f}%) → 평균({cov['avg_pct']:.1f}%) → 현재({cov['latest_pct']:.0f}%, {cov['live_scored']}/{cov['live_total']}종). "
        f"미래 편입주 사전 매수는 100% 차단되었으나, 상장폐지·합병주 가격 누락 한계는 6개월 실시간 봉인으로 최종 검증합니다."
    )

    # 10) Top 25 스캐너 (Tab 2)
    scan_rows = []
    for r_idx, sym in enumerate(top25_syms, start=1):
        sc = float(fac_res["live_scores"].loc[sym])
        raw_d = fac_res["live_raw"].get(sym, {})
        fm = fund_map.get(sym, {"sector": "기타", "roe": "-", "opm": "-", "fpe": "-", "de": "-", "warn": False})
        tw = live_w.get(sym, 0.0) * 100.0
        tw_str = f"<span class='org'>{tw:.1f}%</span>" if tw > 0 else "-"
        if sym in curr_set and sym in prev_set:
            st_html = "<span class='tag-keep'>유지(버퍼)</span>"
        elif sym in curr_set:
            st_html = "<span class='tag-buy'>편입 예정</span>"
        elif sym in prev_set:
            st_html = "<span class='tag-sell'>편출 예정</span>"
        else:
            st_html = "<span class='tag-wait'>대기</span>"
        w_cls = " class='danger'" if fm.get("warn") else ""
        scan_rows.append(
            f"<tr><td>{r_idx}</td><td><b>{sym}</b></td><td>{fm['sector']}</td>"
            f"<td class='org'>{sc:+.2f}</td><td>{raw_d.get('mom_12_1', 0.0):+.1f}%</td>"
            f"<td>{raw_d.get('mom_6_1', 0.0):+.1f}%</td><td>{raw_d.get('vol_126', 0.0):.1f}%</td>"
            f"<td>{tw_str}</td><td{w_cls}>{fm['roe']}</td><td{w_cls}>{fm['opm']}</td>"
            f"<td>{fm['fpe']}</td><td>{fm['de']}</td><td>{st_html}</td></tr>"
        )

    # 11) 봉인 로그 (최근 6건)
    log_rows = []
    for _, r in log_df.head(6).iterrows():
        ex = r["excess_spy_pct"]
        ex_c = "pos" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['signal_date']}</td><td>{r['model']}</td><td>{r['regime']}</td>"
            f"<td class='clip' title='{r['target_weights']}'>{r['target_weights']}</td>"
            f"<td>{r['entry_date'] or '대기'}</td><td>{r['eval_date'] or '대기'}</td>"
            f"<td>{r['port_ret_pct'] or '대기'}</td><td>{r['spy_ret_pct'] or '-'}</td>"
            f"<td>{r['qqq_ret_pct'] or '-'}</td><td class='{ex_c}'>{ex or '-'}</td>"
            f"<td>{r['status']}</td></tr>"
        )

    # 12) Tab 3 — PIT 거품 검증 · 시너지 · Ablation · 연도별
    corr_taa = float(fr.corr(tr))
    corr_spy = float(fr.corr(sr))
    corr_qqq = float(fr.corr(qr))
    sh_gain = st_b70["sharpe"] - st_taa["sharpe"]
    cagr_gain = st_b70["cagr"] - st_taa["cagr"]
    bias_sh_diff = st_fac["sharpe"] - st_stat["sharpe"]
    synergy_rows = "".join([
        f"<tr><td><b>편입편향 제거 효과 (PIT - Static)</b></td><td class='warn'>{bias_cagr_diff:+.2f}%p / {bias_sh_diff:+.2f}</td><td>미래 편입주(PLTR·TSLA 등) 사전 매수 거품 제거폭</td></tr>",
        f"<tr><td>S&amp;P 500 PIT 데이터 커버리지</td><td class='ok'>{cov['first_pct']:.0f}% → {cov['latest_pct']:.0f}%</td><td>평균 {cov['avg_pct']:.1f}% (yfinance 가용 종목 기준)</td></tr>",
        f"<tr><td>1호(TAA) vs 3호(PIT) 상관계수</td><td class='org'>{corr_taa:+.2f}</td><td>SPY {corr_spy:+.2f} / QQQ {corr_qqq:+.2f}</td></tr>",
        f"<tr><td>합산(70:30) CAGR · 샤프 변화</td><td class='pos'>{cagr_gain:+.2f}%p / {sh_gain:+.2f}</td><td>합산 MDD {st_b70['mdd']:.1f}% (단독 {st_fac['mdd']:.1f}%)</td></tr>",
    ])

    ablation_items = [
        ("기준: S&P 500 PIT (Top10 · B25 · InvVol · 15bps)", st_fac, True),
        ("대조: S&P 500 Static (편입편향 미제거)", st_stat, False),
        ("비교: Nasdaq-100 PIT (Top10 · B25 · InvVol)", st_nq, False),
        ("비용 2배 스트레스 (편도 30bps · PIT)", calc_metrics(fac_cost30["net_r"].iloc[oos_slice], fac_cost30["one_way_to"].iloc[oos_slice]), False),
        ("동일비중 변형 (Equal · PIT)", calc_metrics(fac_equal["net_r"].iloc[oos_slice], fac_equal["one_way_to"].iloc[oos_slice]), False),
        ("국면필터 추가 (SPY 200d↓ 50% SHY · PIT)", calc_metrics(fac_reg50["net_r"].iloc[oos_slice], fac_reg50["one_way_to"].iloc[oos_slice]), False),
        ("버퍼 룰 제거 (Top10 즉시 교체 · PIT)", calc_metrics(fac_nobuf["net_r"].iloc[oos_slice], fac_nobuf["one_way_to"].iloc[oos_slice]), False),
        ("순수 모멘텀만 (위험조정 제외 · PIT)", calc_metrics(fac_pure["net_r"].iloc[oos_slice], fac_pure["one_way_to"].iloc[oos_slice]), False),
        ("분산 확대 (Top15 · Buffer 30 · PIT)", calc_metrics(fac_top15["net_r"].iloc[oos_slice], fac_top15["one_way_to"].iloc[oos_slice]), False),
    ]
    ablation_rows = []
    for lbl, st, is_base in ablation_items:
        cls = " class='hl'" if is_base else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.80 else "warn")
        ablation_rows.append(
            f"<tr{cls}><td>{lbl}</td><td>{st['cagr']:+.2f}%</td><td class='{sh_cls}'>{st['sharpe']:.2f}</td>"
            f"<td>{st['mdd']:.1f}%</td><td>{st['mdd_dur_days']}일</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    yr_df = pd.DataFrame({
        "fac": fr, "stat": stat_r, "nq": nq_r, "taa": tr, "spy": sr, "qqq": qr,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(10).iterrows():
        yr_lbl = str(dt_y.year) + (" (YTD)" if dt_y.year == close_df.index[-1].year else "")
        cells = []
        for col in ("fac", "stat", "nq", "taa", "spy", "qqq"):
            v = float(row_y[col])
            cc = "pos" if v > 0 else ("danger" if v < 0 else "")
            cells.append(f"<td class='{cc}'>{v:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_lbl}</b></td>{''.join(cells)}</tr>")

    consistency_note = (
        f"* S&P 500 PIT 현재 낙폭 지속: {st_fac['cur_dd_days']}거래일 | "
        f"합산(70:30) 현재 낙폭 지속: {st_b70['cur_dd_days']}거래일 | "
        f"다운로드 성공 종목 총 {len(valid_stocks)}개."
    )

    eq_df = pd.DataFrame({
        "fac": st_fac["equity"] * 100.0,
        "stat": st_stat["equity"] * 100.0,
        "nq": st_nq["equity"] * 100.0,
        "b70": st_b70["equity"] * 100.0,
        "qqq": st_qqq["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()
    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "fac": [round(float(x), 2) for x in eq_df["fac"]],
        "stat": [round(float(x), 2) for x in eq_df["stat"]],
        "nq": [round(float(x), 2) for x in eq_df["nq"]],
        "b70": [round(float(x), 2) for x in eq_df["b70"]],
        "qqq": [round(float(x), 2) for x in eq_df["qqq"]],
        "spy": [round(float(x), 2) for x in eq_df["spy"]],
    }

    oos_period = f"{close_df.index[oos_s].strftime('%Y-%m-%d')} ~ {live_date}"
    html = (
        HTML_TEMPLATE
        .replace("__OOS_PERIOD__", oos_period)
        .replace("__REBAL_DATE__", last_rebal["sig_date"])
        .replace("__LIVE_DATE__", live_date)
        .replace("__PIT_SRC__", sp_src)
        .replace("__NOW_STR__", now_str)
        .replace("__DIAG_BADGES__", diag_badges)
        .replace("__PERF_ROWS__", "".join(perf_rows))
        .replace("__REGIME_BADGE__", regime_badge)
        .replace("__WEIGHT_BARS__", "".join(weight_bars))
        .replace("__SECTOR_NOTE__", sector_note)
        .replace("__SUB_ROWS__", "".join(sub_rows))
        .replace("__PIT_NOTE__", pit_note)
        .replace("__SCAN_ROWS__", "".join(scan_rows))
        .replace("__LIVE_SCORED__", str(cov["live_scored"]))
        .replace("__LIVE_TOTAL__", str(cov["live_total"]))
        .replace("__LOG_ROWS__", "".join(log_rows))
        .replace("__SYNERGY_ROWS__", synergy_rows)
        .replace("__ABLATION_ROWS__", "".join(ablation_rows))
        .replace("__YEARLY_ROWS__", "".join(yearly_rows))
        .replace("__CONSISTENCY_NOTE__", consistency_note)
        .replace("__CHART_JSON__", json.dumps(chart_payload))
    )

    out_path = Path("docs/quant_factor_report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated {out_path} ({MODEL_VERSION}) | ValidStocks={len(valid_stocks)} | "
        f"PIT_Cov={cov['avg_pct']:.1f}% | LookAhead={la['passed']} | "
        f"PIT_CAGR={st_fac['cagr']:+.2f}% (Static={st_stat['cagr']:+.2f}%) | "
        f"PIT_Sharpe={st_fac['sharpe']:.2f} | PIT_MDD={st_fac['mdd']:.1f}%"
    )


if __name__ == "__main__":
    main()
