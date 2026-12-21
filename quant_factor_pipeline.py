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

# S&P 500 공식 11개 GICS 섹터 SPDR ETF (사후 테마 선정 배제 · 생존자 편향 0%)
SECTOR_META = {
    "XLK": ("IT · 기술", "성장/반도체·SW"),
    "XLF": ("금융", "은행·보험·결제"),
    "XLV": ("헬스케어", "제약·바이오·의료"),
    "XLE": ("에너지", "정유·석유·가스"),
    "XLI": ("산업재", "방산·항공·기계"),
    "XLY": ("경기소비재", "이커머스·자동차·유통"),
    "XLP": ("필수소비재", "식품·생활용품 방어"),
    "XLU": ("유틸리티", "전력·가스·금리민감"),
    "XLB": ("소재", "화학·금속·원자재"),
    "XLRE": ("리츠 · 부동산", "데이터센터·물류리츠"),
    "XLC": ("통신 · 미디어", "플랫폼·통신·엔터"),
}
SECTOR_ASSETS = list(SECTOR_META.keys())
SAFE_ASSET = "SHY"
ALL_SECTOR_COLS = SECTOR_ASSETS + [SAFE_ASSET]

# 1호(TAA v2.2) 비교용 벤치마크
TAA_RISK_ASSETS = ["SPY", "QQQ", "EWY", "EFA", "GLD", "TLT"]
BENCH_ASSETS = list(dict.fromkeys(TAA_RISK_ASSETS + [SAFE_ASSET]))
ALL_FETCH_ASSETS = list(dict.fromkeys(SECTOR_ASSETS + BENCH_ASSETS))

# 6개 서브 모델 (속도 3종 × 집중도 2종 — 기존 TAA v2.2와 동일 규율)
SUB_CANDIDATES = {
    "Fast_Top2": ((21, 63, 126), 2),
    "Fast_Top3": ((21, 63, 126), 3),
    "Bal_Top2": ((63, 126, 189), 2),
    "Bal_Top3": ((63, 126, 189), 3),
    "Slow_Top2": ((63, 126, 252), 2),
    "Slow_Top3": ((63, 126, 252), 3),
}
TOP2_ONLY_KEYS = ["Fast_Top2", "Bal_Top2", "Slow_Top2"]
TOP3_ONLY_KEYS = ["Fast_Top3", "Bal_Top3", "Slow_Top3"]

MODEL_VERSION = "v1.0"
PRIMARY_MODEL_NAME = "US_Sector_Ens6"
WARMUP_DAYS = 252        # 12개월 모멘텀 확보
BAND_THRESHOLD = 0.05    # ±5%p 비중 밴드 필터
COST_BPS = 10.0          # 미국 대형 SPDR ETF 편도 10bps (스트레스 20bps 병기)
LOOKAHEAD_CUTOFF = 60    # 선행편향 절단 테스트 (최근 60거래일)
VALIDATION_MONTHS = 6    # 실전 투입 전 목표 봉인 검증 개월 수


def is_us_closed() -> tuple[bool, datetime.date]:
    now_us = datetime.now(TZ_US)
    closed = (now_us.hour > 16) or (now_us.hour == 16 and now_us.minute >= 15)
    return closed, now_us.date()


def fetch_close_panel(period: str = "12y") -> pd.DataFrame:
    """SPY 거래일 달력 기준 정렬 (후발 상장 XLRE·XLC는 bfill 절대 금지 — 엄격 인과)."""
    closed, today_us = is_us_closed()
    raw = yf.download(
        tickers=ALL_FETCH_ASSETS,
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

    # 벤치마크 7종은 모두 2007년 이전 상장 → 결측 보정 안전
    for b in BENCH_ASSETS:
        if b not in close_df.columns or close_df[b].dropna().empty:
            raise RuntimeError(f"Missing benchmark: {b}")
    close_df[BENCH_ASSETS] = close_df[BENCH_ASSETS].ffill().bfill()

    # 섹터 ETF는 인과적 ffill(최대 2일)만 허용, 상장 전 NaN은 절대 채우지 않음
    for s in SECTOR_ASSETS:
        if s not in close_df.columns:
            close_df[s] = np.nan
        else:
            close_df[s] = close_df[s].ffill(limit=2)

    return close_df[ALL_FETCH_ASSETS].copy()


def calc_submodel_weights_at(
    px_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    idx_i: int,
    lbs: tuple[int, ...],
    top_k: int,
    use_abs_mom: bool = True,
    weight_mode: str = "inv_vol",
) -> tuple[dict[str, float], list[str]]:
    """시점 idx_i 이하 데이터만으로 단일 섹터 모멘텀 모델 비중 계산."""
    w = {c: 0.0 for c in ALL_SECTOR_COLS}
    if idx_i < max(lbs):
        w[SAFE_ASSET] = 1.0
        return w, []

    shy_p0 = float(px_df[SAFE_ASSET].iloc[idx_i])
    shy_mom = float(np.mean([shy_p0 / float(px_df[SAFE_ASSET].iloc[idx_i - lb]) - 1.0 for lb in lbs]))

    mom_scores: dict[str, float] = {}
    vol60_map: dict[str, float] = {}
    r_win = ret_df.iloc[idx_i - 59 : idx_i + 1]

    for sym in SECTOR_ASSETS:
        p_now = px_df[sym].iloc[idx_i]
        if not (pd.notna(p_now) and float(p_now) > 0):
            continue
        p_lags = [px_df[sym].iloc[idx_i - lb] for lb in lbs]
        if any(not (pd.notna(pl) and float(pl) > 0) for pl in p_lags):
            continue
        r_s = r_win[sym].dropna()
        if len(r_s) < 40:
            continue
        v = float(r_s.std(ddof=1))
        if not np.isfinite(v) or v <= 1e-5:
            continue
        mom_scores[sym] = float(np.mean([float(p_now) / float(pl) - 1.0 for pl in p_lags]))
        vol60_map[sym] = max(v, 0.003)

    if not mom_scores:
        w[SAFE_ASSET] = 1.0
        return w, []

    ranked = sorted(mom_scores.keys(), key=lambda x: mom_scores[x], reverse=True)[:top_k]
    passed = [s for s in ranked if (not use_abs_mom or mom_scores[s] > shy_mom)]

    w[SAFE_ASSET] = (top_k - len(passed)) / top_k
    if passed:
        risk_budget = len(passed) / top_k
        if weight_mode == "inv_vol":
            inv_v = {s: 1.0 / vol60_map[s] for s in passed}
            tot = sum(inv_v.values())
            for s in passed:
                w[s] = float(risk_budget * inv_v[s] / tot)
        else:
            eq = risk_budget / len(passed)
            for s in passed:
                w[s] = float(eq)

    return w, passed


def run_sector_engine(
    close_df: pd.DataFrame,
    cand_keys: list[str] | None = None,
    use_abs_mom: bool = True,
    weight_mode: str = "inv_vol",
    band_threshold: float = BAND_THRESHOLD,
    cost_bps: float = COST_BPS,
) -> dict:
    keys = cand_keys or list(SUB_CANDIDATES.keys())
    px = close_df[ALL_SECTOR_COLS]
    ret_df = px.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

    idx = px.index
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
        sub_ws = []
        for k in keys:
            lbs, tk = SUB_CANDIDATES[k]
            sw, _ = calc_submodel_weights_at(
                px, ret_df, i, lbs, tk, use_abs_mom=use_abs_mom, weight_mode=weight_mode,
            )
            sub_ws.append(sw)
        avg_w = {c: float(np.mean([sw[c] for sw in sub_ws])) for c in ALL_SECTOR_COLS}
        tot = sum(avg_w.values())
        if tot > 0:
            avg_w = {c: v / tot for c, v in avg_w.items()}
        exec_map[i + 1] = avg_w
        rebal_records.append({
            "sig_idx": i,
            "exec_idx": i + 1,
            "sig_date": idx[i].strftime("%Y-%m-%d"),
            "exec_date": idx[i + 1].strftime("%Y-%m-%d"),
            "weights": dict(avg_w),
            "risk_pct": (1.0 - avg_w.get(SAFE_ASSET, 0.0)) * 100.0,
        })

    ret_mat = ret_df.fillna(0.0).values.astype(float)
    net_rets = np.zeros(n, dtype=float)
    one_way_to = np.zeros(n, dtype=float)
    risk_exp = np.zeros(n, dtype=float)

    w = np.zeros(len(ALL_SECTOR_COLS), dtype=float)
    safe_i = ALL_SECTOR_COLS.index(SAFE_ASSET)
    w[safe_i] = 1.0

    for t in range(1, n):
        r_t = ret_mat[t]
        gross_r = float(np.dot(w, r_t))
        risk_exp[t] = 1.0 - float(w[safe_i])

        w_after = w * (1.0 + r_t)
        denom = w_after.sum()
        if denom > 0:
            w = w_after / denom

        cost = 0.0
        if t in exec_map:
            target = np.array([exec_map[t][c] for c in ALL_SECTOR_COLS], dtype=float)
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

    # 실시간 최신 종가 프리뷰 & 6개 서브 모델별 선택 현황
    last_i = n - 1
    live_sub_ws = {}
    live_pick_counts = {s: 0 for s in SECTOR_ASSETS}
    for k in keys:
        lbs, tk = SUB_CANDIDATES[k]
        sw, passed = calc_submodel_weights_at(
            px, ret_df, last_i, lbs, tk, use_abs_mom=use_abs_mom, weight_mode=weight_mode,
        )
        live_sub_ws[k] = sw
        for s in passed:
            live_pick_counts[s] += 1

    live_weights = {c: float(np.mean([live_sub_ws[k][c] for k in keys])) for c in ALL_SECTOR_COLS}
    tot_l = sum(live_weights.values())
    if tot_l > 0:
        live_weights = {c: v / tot_l for c, v in live_weights.items()}

    # 현재 기준 보유 비중 (실계좌 미연동 시 직전 월말 확정 비중이 drift된 결과)
    cur_drift_weights = {c: float(w[j]) for j, c in enumerate(ALL_SECTOR_COLS)}

    return {
        "net_r": pd.Series(net_rets, index=idx),
        "one_way_to": pd.Series(one_way_to, index=idx),
        "risk_exp": pd.Series(risk_exp, index=idx),
        "exec_map": exec_map,
        "rebal_records": rebal_records,
        "oos_start": rebal_indices[0] + 1,
        "live_weights": live_weights,
        "live_sub_ws": live_sub_ws,
        "live_pick_counts": live_pick_counts,
        "cur_drift_weights": cur_drift_weights,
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
        for lbs, top_k in SUB_CANDIDATES.values():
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


def verify_no_lookahead(close_df: pd.DataFrame, full_res: dict, cutoff: int = LOOKAHEAD_CUTOFF) -> dict:
    if len(close_df) <= WARMUP_DAYS + cutoff + 40:
        return {"passed": False, "detail": "데이터 부족"}

    close_trunc = close_df.iloc[:-cutoff].copy()
    trunc_res = run_sector_engine(close_trunc)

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


def calc_metrics(r: pd.Series, to: pd.Series | None = None, exp: pd.Series | None = None) -> dict:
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
    avg_exp = float(exp.mean() * 100.0) if (exp is not None and len(exp) > 0) else 100.0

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
        "avg_exp": avg_exp,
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
        "signal_date", "model", "risk_pct", "target_weights", "entry_date", "eval_date",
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
            "risk_pct": f"{last_rebal['risk_pct']:.0f}%",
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
<title>Quant Sector v1.0 — 미국 11개 공식 섹터 ETF 로테이션 (3호 공격형)</title>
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
  .w-name { width: 145px; color: #c9d1d9; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .w-bar-bg { flex: 1; height: 6px; background: #262626; border-radius: 4px; overflow: hidden; }
  .w-bar { height: 100%; background: #ffa657; border-radius: 4px; }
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
    <h2>Quant Sector v1.0 — 미국 11개 공식 섹터 ETF 공격형 로테이션 (Ensemble_All6 · 60d InvVol · ±5%p 밴드 · 10bps)</h2>
    <div class="meta">OOS: __OOS_PERIOD__ | 직전 월말 확정: __REBAL_DATE__ | 기준 종가: __LIVE_DATE__ | Updated: __NOW_STR__</div>
  </div>

  <div class="top-bar">
    <div class="diag-bar">__DIAG_BADGES__</div>
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('tab-live', this)">1. 실전 요약 · 비중 · 봉인 로그</button>
      <button class="tab-btn" onclick="switchTab('tab-scan', this)">2. 11개 섹터 모멘텀 스캐너</button>
      <button class="tab-btn" onclick="switchTab('tab-val', this)">3. Ablation · TAA 합산 · 연도별</button>
    </div>
  </div>

  <!-- TAB 1 -->
  <div id="tab-live" class="tab-pane active">
    <div class="section-title" style="margin-top:2px;">1. 외표본(OOS) 성과 비교 — 생존자 편향 0% (미국 공식 11개 섹터 SPDR ETF)</div>
    <table>
      <thead>
        <tr>
          <th>전략 구분</th><th>연복리(CAGR)</th><th>순샤프</th><th>최대낙폭(MDD)</th>
          <th>MDD 최대기간</th><th>칼마</th><th>월간 승률</th><th>평균 주식노출</th><th>연 회전율</th>
        </tr>
      </thead>
      <tbody>__PERF_ROWS__</tbody>
    </table>

    <div class="chart-box"><canvas id="eqChart"></canvas></div>

    <div class="grid-2" style="margin-top: 6px;">
      <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
          <span style="font-size:11px; font-weight:700;">2. 실시간 목표 비중 미리보기 (오늘 월말 가정)</span>
          <span class="badge">__REGIME_BADGE__</span>
        </div>
        __WEIGHT_BARS__
        <div class="sub-note">* 6개 서브 모델(Fast·Bal·Slow × Top2·Top3)의 평균 비중이며, <b>SHY보다 약한 섹터 슬롯은 자동 현금 대피</b>됩니다.</div>
      </div>

      <div class="panel">
        <div style="font-size:11px; font-weight:700; margin-bottom:4px;">3. 6개월 실시간 봉인 검증 현황 &amp; 6개 서브 모델 합의</div>
        <table>
          <thead><tr><th>항목</th><th>현재 수치</th><th>기준 · 해석</th></tr></thead>
          <tbody>__SUB_ROWS__</tbody>
        </table>
        <div class="sub-note">* <b>생존자 편향 0%:</b> 상장폐지·편입 착시가 없는 S&amp;P 500 공식 11개 섹터 ETF로만 구성했습니다(XLRE 2016~, XLC 2019~ 인과 편입).</div>
      </div>
    </div>

    <div class="section-title">4. 월말 실전 봉인 로그 (6개월 페이퍼 검증용 · quant_factor_signals_log.csv · 최근 6건)</div>
    <table>
      <thead>
        <tr>
          <th>시그널일</th><th>모델</th><th>주식노출</th><th>봉인 목표 비중</th><th>진입일</th><th>평가일</th>
          <th>모델</th><th>SPY</th><th>QQQ</th><th>vs SPY</th><th>상태</th>
        </tr>
      </thead>
      <tbody>__LOG_ROWS__</tbody>
    </table>
  </div>

  <!-- TAB 2 -->
  <div id="tab-scan" class="tab-pane">
    <div class="section-title" style="margin-top:2px;">미국 11개 공식 섹터 ETF 모멘텀 랭킹 스캐너 (기준 종가: __LIVE_DATE__ · SHY 대비 절대모멘텀 판정 포함)</div>
    <table>
      <thead>
        <tr>
          <th>순위</th><th>티커</th><th>섹터명</th><th>대표 성격</th><th>1M</th><th>3M</th>
          <th>6M</th><th>12M</th><th>복합평균</th><th>vs SHY</th><th>60d 변동성</th><th>6모델 채택</th><th>목표비중</th>
        </tr>
      </thead>
      <tbody>__SCAN_ROWS__</tbody>
    </table>
    <div class="sub-note">__SHY_BENCH_NOTE__</div>
  </div>

  <!-- TAB 3 -->
  <div id="tab-val" class="tab-pane">
    <div class="grid-2" style="margin-top: 2px;">
      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">A. 1호(TAA v2.2) + 3호(Sector v1.0) 합산 시너지 진단</div>
        <table>
          <thead><tr><th>진단 항목</th><th>측정 수치</th><th>해석</th></tr></thead>
          <tbody>__SYNERGY_ROWS__</tbody>
        </table>
      </div>

      <div class="panel">
        <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">B. 레이어 제거(Ablation) · 집중도 · 비용 스트레스</div>
        <table>
          <thead><tr><th>변형 조건</th><th>CAGR</th><th>순샤프</th><th>MDD</th><th>MDD 기간</th><th>연 회전율</th></tr></thead>
          <tbody>__ABLATION_ROWS__</tbody>
        </table>
      </div>
    </div>

    <div class="panel" style="margin-top: 8px;">
      <div style="font-size:11.5px; font-weight:700; margin-bottom:5px;">C. 연도별 OOS 수익률 비교 (2022년 섹터 방어력 vs 강세장 돌파력 확인)</div>
      <table>
        <thead><tr><th>연도</th><th>Sector Ens6 (주력)</th><th>Sector Top2 (공격)</th><th>절대모멘텀 OFF</th><th>TAA v2.2 (1호)</th><th>SPY</th><th>QQQ</th></tr></thead>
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
      { label: 'Sector v1.0 (Ens6 · 주력)', data: chartData.sec, borderColor: '#ffa657', borderWidth: 2.2, pointRadius: 0 },
      { label: 'Sector Top2 집중 (초공격)', data: chartData.top2, borderColor: '#ff7b72', borderWidth: 1.4, borderDash: [3, 2], pointRadius: 0 },
      { label: '절대모멘텀 OFF (상시 100%)', data: chartData.noabs, borderColor: '#d2a8ff', borderWidth: 1.3, pointRadius: 0 },
      { label: '합산 (TAA 50 + Sector 50)', data: chartData.b50, borderColor: '#3fb950', borderWidth: 1.9, pointRadius: 0 },
      { label: 'QQQ 단순보유', data: chartData.qqq, borderColor: '#bc8cff', borderWidth: 1.2, borderDash: [4, 3], pointRadius: 0 },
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
    close_df = fetch_close_panel(period="12y")
    daily_ret = close_df.pct_change(fill_method=None).fillna(0.0)

    # 1) 주력(Sector Ens6) & 변형군 실행
    sec_res = run_sector_engine(close_df, use_abs_mom=True, weight_mode="inv_vol", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    sec_top2 = run_sector_engine(close_df, cand_keys=TOP2_ONLY_KEYS, use_abs_mom=True, weight_mode="inv_vol", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    sec_top3 = run_sector_engine(close_df, cand_keys=TOP3_ONLY_KEYS, use_abs_mom=True, weight_mode="inv_vol", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    sec_noabs = run_sector_engine(close_df, use_abs_mom=False, weight_mode="inv_vol", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    sec_top2_noabs = run_sector_engine(close_df, cand_keys=TOP2_ONLY_KEYS, use_abs_mom=False, weight_mode="inv_vol", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    sec_eq = run_sector_engine(close_df, use_abs_mom=True, weight_mode="equal", band_threshold=BAND_THRESHOLD, cost_bps=COST_BPS)
    sec_noband = run_sector_engine(close_df, use_abs_mom=True, weight_mode="inv_vol", band_threshold=0.0, cost_bps=COST_BPS)
    sec_cost20 = run_sector_engine(close_df, use_abs_mom=True, weight_mode="inv_vol", band_threshold=BAND_THRESHOLD, cost_bps=20.0)

    taa_r, taa_to = compute_taa_v22_reference(close_df)

    oos_s = sec_res["oos_start"]
    oos_slice = slice(oos_s, None)

    sr_sec = sec_res["net_r"].iloc[oos_slice]
    to_sec = sec_res["one_way_to"].iloc[oos_slice]
    ex_sec = sec_res["risk_exp"].iloc[oos_slice]

    sr_top2 = sec_top2["net_r"].iloc[oos_slice]
    sr_noabs = sec_noabs["net_r"].iloc[oos_slice]
    tr = taa_r.iloc[oos_slice]
    tto = taa_to.iloc[oos_slice]
    spy_r = daily_ret["SPY"].iloc[oos_slice]
    qqq_r = daily_ret["QQQ"].iloc[oos_slice]

    b50_r = combine_monthly(tr, sr_sec, 0.50, 0.50)

    st_sec = calc_metrics(sr_sec, to_sec, ex_sec)
    st_top2 = calc_metrics(sr_top2, sec_top2["one_way_to"].iloc[oos_slice], sec_top2["risk_exp"].iloc[oos_slice])
    st_noabs = calc_metrics(sr_noabs, sec_noabs["one_way_to"].iloc[oos_slice], sec_noabs["risk_exp"].iloc[oos_slice])
    st_b50 = calc_metrics(b50_r, 0.50 * tto + 0.50 * to_sec, None)
    st_taa = calc_metrics(tr, tto, None)
    st_spy = calc_metrics(spy_r)
    st_qqq = calc_metrics(qqq_r)

    # 2) 무결성 진단
    la = verify_no_lookahead(close_df, sec_res, cutoff=LOOKAHEAD_CUTOFF)
    out_check = check_outliers(close_df, SECTOR_ASSETS + ["SPY", "QQQ"])

    # 3) 봉인 로그 갱신
    now_str = datetime.now(TZ_KR).strftime("%Y-%m-%d %H:%M KST")
    live_date = close_df.index[-1].strftime("%Y-%m-%d")
    last_rebal = sec_res["rebal_records"][-1]
    log_df, fwd = update_signal_log(Path("quant_factor_signals_log.csv"), close_df, last_rebal, now_str)

    # 4) 상단 진단 배지
    la_cls = "ok" if la["passed"] else "danger"
    out_cls = "ok" if out_check["clean"] else "warn"
    out_txt = "섹터 4σ 이상치: 없음" if out_check["clean"] else f"4σ 이상치 {out_check['count']}건: {', '.join(out_check['hits'][:2])}"
    prog_cls = "ok" if fwd["closed_months"] >= VALIDATION_MONTHS else "blue"
    diag_badges = "".join([
        "<span class='pill ok'>생존자 편향: 0% (공식 11개 섹터 SPDR)</span>",
        f"<span class='pill {la_cls}'>선행편향: {la['detail']}</span>",
        f"<span class='pill {prog_cls}'>6M 검증: {fwd['closed_months']}/{VALIDATION_MONTHS}개월 확정</span>",
        f"<span class='pill {out_cls}'>{out_txt}</span>",
    ])

    # 5) 성과 비교 표
    perf_list = [
        ("Sector v1.0 (주력 · Ens6 · AbsMom · ±5%p)", st_sec, "hl"),
        ("Sector Top2 집중 (공격형 · 3속도 Top2)", st_top2, ""),
        ("Sector 절대모멘텀 OFF (상시 100% 업종순환)", st_noabs, ""),
        ("합산 (TAA 50% + Sector v1.0 50%)", st_b50, "hl2"),
        ("TAA v2.2 (1호 · 글로벌 ETF 모멘텀)", st_taa, ""),
        ("QQQ 단순보유 (고성장 비교군)", st_qqq, ""),
        ("SPY 단순보유 (기준 벤치마크)", st_spy, ""),
    ]
    perf_rows = []
    for label, st, rc in perf_list:
        attr = f" class='{rc}'" if rc else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.85 else "warn")
        exp_str = f"{st['avg_exp']:.1f}%" if "Sector" in label and "합산" not in label else "-"
        to_str = f"{st['ann_to']:.0f}%" if st["ann_to"] > 0 else "-"
        perf_rows.append(
            f"<tr{attr}><td><b>{label}</b></td><td>{st['cagr']:+.2f}%</td>"
            f"<td class='{sh_cls}'>{st['sharpe']:.2f}</td><td>{st['mdd']:.1f}%</td>"
            f"<td>{st['mdd_dur_days']}일 ({st['mdd_dur_mo']:.1f}m)</td><td>{st['calmar']:.2f}</td>"
            f"<td>{st['win_rate']:.1f}%</td><td>{exp_str}</td><td>{to_str}</td></tr>"
        )

    # 6) 목표 비중 바
    live_w = sec_res["live_weights"]
    live_risk_pct = (1.0 - live_w.get(SAFE_ASSET, 0.0)) * 100.0
    regime_badge = f"주식 섹터 {live_risk_pct:.0f}% / SHY {100.0 - live_risk_pct:.0f}%"
    weight_bars = []
    for sym, w_val in sorted(live_w.items(), key=lambda x: (-x[1], x[0])):
        if w_val < 0.005:
            continue
        pct = w_val * 100.0
        if sym == SAFE_ASSET:
            lbl = "SHY · 단기국채(대피)"
            bar_cls = "w-bar safe"
        else:
            lbl = f"{sym} · {SECTOR_META[sym][0]}"
            bar_cls = "w-bar"
        weight_bars.append(
            f"<div class='w-row'><span class='w-name'>{lbl}</span>"
            f"<div class='w-bar-bg'><div class='{bar_cls}' style='width:{min(100.0, pct):.1f}%'></div></div>"
            f"<span class='w-val'>{pct:.1f}%</span></div>"
        )

    # 7) 6개월 봉인 진행 현황 & 밴드 체크
    drift_w = sec_res["cur_drift_weights"]
    band_hits = [
        f"{sym}({(live_w[sym] - drift_w[sym]) * 100.0:+.1f}%p)"
        for sym in ALL_SECTOR_COLS
        if abs(live_w[sym] - drift_w[sym]) >= BAND_THRESHOLD
    ]
    ex_cls = "pos" if fwd["excess_spy_pct"] >= 0 else "danger"
    sub_rows = "".join([
        f"<tr><td><b>봉인 검증 진행</b></td><td class='org'>{fwd['closed_months']} / {VALIDATION_MONTHS}개월 확정</td><td>월말 마감마다 자동 봉인 (총 {fwd['total_months']}건)</td></tr>",
        f"<tr><td>실시간 누적 수익률</td><td class='ok'>{fwd['cum_port_pct']:+.2f}%</td><td>첫 봉인 진입일 이후 복리 누적</td></tr>",
        f"<tr><td>SPY / QQQ 동일기간</td><td>{fwd['cum_spy_pct']:+.2f}% / {fwd['cum_qqq_pct']:+.2f}%</td><td>초과(vs SPY): <span class='{ex_cls}'>{fwd['excess_spy_pct']:+.2f}%p</span></td></tr>",
        f"<tr><td>±5%p 밴드 이탈 ({len(band_hits)})</td><td class='warn'>{', '.join(band_hits[:3]) if band_hits else '없음 (유지)'}</td><td>직전 월말 이후 드리프트 대비</td></tr>",
        f"<tr><td>Top2 초공격 프리뷰</td><td class='clip'>{weights_to_str(sec_top2['live_weights'])}</td><td>3속도 Top 2 단독 비중 참고</td></tr>",
    ])

    # 8) Tab 2 — 11개 섹터 모멘텀 스캐너
    px_s = close_df[ALL_SECTOR_COLS]
    ret_s = px_s.pct_change(fill_method=None)
    shy_r1 = float(px_s[SAFE_ASSET].iloc[-1] / px_s[SAFE_ASSET].iloc[-22] - 1.0) * 100.0
    shy_r3 = float(px_s[SAFE_ASSET].iloc[-1] / px_s[SAFE_ASSET].iloc[-64] - 1.0) * 100.0
    shy_r6 = float(px_s[SAFE_ASSET].iloc[-1] / px_s[SAFE_ASSET].iloc[-127] - 1.0) * 100.0
    shy_r12 = float(px_s[SAFE_ASSET].iloc[-1] / px_s[SAFE_ASSET].iloc[-253] - 1.0) * 100.0
    shy_avg = (shy_r1 + shy_r3 + shy_r6 + shy_r12) / 4.0

    scan_data = []
    for sym in SECTOR_ASSETS:
        p0 = float(px_s[sym].iloc[-1])
        r1 = float(p0 / px_s[sym].iloc[-22] - 1.0) * 100.0
        r3 = float(p0 / px_s[sym].iloc[-64] - 1.0) * 100.0
        r6 = float(p0 / px_s[sym].iloc[-127] - 1.0) * 100.0
        r12 = float(p0 / px_s[sym].iloc[-253] - 1.0) * 100.0
        avg_m = (r1 + r3 + r6 + r12) / 4.0
        vol60 = float(ret_s[sym].iloc[-60:].std(ddof=1) * np.sqrt(252.0) * 100.0)
        scan_data.append((avg_m, sym, r1, r3, r6, r12, vol60))
    scan_data.sort(key=lambda x: -x[0])

    scan_rows = []
    for rank_i, (avg_m, sym, r1, r3, r6, r12, vol60) in enumerate(scan_data, start=1):
        nm, desc = SECTOR_META[sym]
        vs_shy = avg_m - shy_avg
        vs_html = f"<span class='pos'>PASS ({vs_shy:+.1f}%)</span>" if vs_shy > 0 else f"<span class='danger'>FAIL ({vs_shy:+.1f}%)</span>"
        picks = sec_res["live_pick_counts"].get(sym, 0)
        tw = live_w.get(sym, 0.0) * 100.0
        tw_html = f"<span class='org'>{tw:.1f}%</span>" if tw >= 0.5 else "-"
        scan_rows.append(
            f"<tr><td>{rank_i}</td><td><b>{sym}</b></td><td>{nm}</td><td>{desc}</td>"
            f"<td>{r1:+.1f}%</td><td>{r3:+.1f}%</td><td>{r6:+.1f}%</td><td>{r12:+.1f}%</td>"
            f"<td class='{'pos' if avg_m > 0 else 'danger'}'>{avg_m:+.1f}%</td><td>{vs_html}</td>"
            f"<td>{vol60:.1f}%</td><td>{picks}/6</td><td>{tw_html}</td></tr>"
        )
    shy_bench_note = (
        f"* 절대모멘텀 기준선 <b>SHY(단기국채)</b>: 1M {shy_r1:+.1f}% | 3M {shy_r3:+.1f}% | "
        f"6M {shy_r6:+.1f}% | 12M {shy_r12:+.1f}% | 4구간 평균 <b>{shy_avg:+.1f}%</b>. "
        f"6개 서브 모델(Fast·Bal·Slow × Top2·Top3) 중 채택된 횟수만큼 역변동성 비중이 배정됩니다."
    )

    # 9) 봉인 로그 표
    log_rows = []
    for _, r in log_df.head(6).iterrows():
        ex = r["excess_spy_pct"]
        ex_c = "pos" if str(ex).startswith("+") else ("danger" if str(ex).startswith("-") else "")
        log_rows.append(
            f"<tr><td>{r['signal_date']}</td><td>{r['model']}</td><td>{r['risk_pct']}</td>"
            f"<td class='clip' title='{r['target_weights']}'>{r['target_weights']}</td>"
            f"<td>{r['entry_date'] or '대기'}</td><td>{r['eval_date'] or '대기'}</td>"
            f"<td>{r['port_ret_pct'] or '대기'}</td><td>{r['spy_ret_pct'] or '-'}</td>"
            f"<td>{r['qqq_ret_pct'] or '-'}</td><td class='{ex_c}'>{ex or '-'}</td>"
            f"<td>{r['status']}</td></tr>"
        )

    # 10) Tab 3 — 시너지 · Ablation · 연도별
    corr_taa = float(sr_sec.corr(tr))
    corr_spy = float(sr_sec.corr(spy_r))
    corr_qqq = float(sr_sec.corr(qqq_r))
    sh_gain = st_b50["sharpe"] - st_taa["sharpe"]
    cagr_gain = st_b50["cagr"] - st_taa["cagr"]
    synergy_rows = "".join([
        f"<tr><td><b>1호(TAA) vs 3호(Sector) 일간 상관계수</b></td><td class='org'>{corr_taa:+.2f}</td><td>SPY {corr_spy:+.2f} / QQQ {corr_qqq:+.2f}</td></tr>",
        f"<tr><td>합산(50:50) CAGR · 샤프 변화</td><td class='pos'>{cagr_gain:+.2f}%p / {sh_gain:+.2f}</td><td>1호 단독({st_taa['cagr']:+.2f}% · {st_taa['sharpe']:.2f}) 대비</td></tr>",
        f"<tr><td>합산(50:50) MDD · 회복기간</td><td class='ok'>{st_b50['mdd']:.1f}% / {st_b50['mdd_dur_days']}일</td><td>1호 단독({st_taa['mdd']:.1f}% / {st_taa['mdd_dur_days']}일) 대비</td></tr>",
        f"<tr><td>Sector 단독 평균 주식 노출</td><td>{st_sec['avg_exp']:.1f}%</td><td>약세 구간 SHY 자동 대피 비율 반영</td></tr>",
    ])

    ablation_items = [
        ("기준: Sector v1.0 (Ens6 · AbsMom · InvVol · ±5%p · 10bps)", st_sec, True),
        ("비용 2배 스트레스 (편도 20bps)", calc_metrics(sec_cost20["net_r"].iloc[oos_slice], sec_cost20["one_way_to"].iloc[oos_slice]), False),
        ("Top 2 초집중 (Fast/Bal/Slow Top2 · AbsMom)", st_top2, False),
        ("Top 3 분산 (Fast/Bal/Slow Top3 · AbsMom)", calc_metrics(sec_top3["net_r"].iloc[oos_slice], sec_top3["one_way_to"].iloc[oos_slice]), False),
        ("절대모멘텀 OFF (Ens6 · 상시 100% 업종순환)", st_noabs, False),
        ("Top 2 + 절대모멘텀 OFF (최대 공격형)", calc_metrics(sec_top2_noabs["net_r"].iloc[oos_slice], sec_top2_noabs["one_way_to"].iloc[oos_slice]), False),
        ("동일비중 변형 (InvVol 제거)", calc_metrics(sec_eq["net_r"].iloc[oos_slice], sec_eq["one_way_to"].iloc[oos_slice]), False),
        ("±5%p 밴드 제거 (매월 전량 교체)", calc_metrics(sec_noband["net_r"].iloc[oos_slice], sec_noband["one_way_to"].iloc[oos_slice]), False),
    ]
    ablation_rows = []
    for lbl, st, is_base in ablation_items:
        cls = " class='hl'" if is_base else ""
        sh_cls = "pos" if st["sharpe"] >= 1.0 else ("ok" if st["sharpe"] >= 0.85 else "warn")
        ablation_rows.append(
            f"<tr{cls}><td>{lbl}</td><td>{st['cagr']:+.2f}%</td><td class='{sh_cls}'>{st['sharpe']:.2f}</td>"
            f"<td>{st['mdd']:.1f}%</td><td>{st['mdd_dur_days']}일</td><td>{st['ann_to']:.0f}%</td></tr>"
        )

    yr_df = pd.DataFrame({
        "sec": sr_sec, "top2": sr_top2, "noabs": sr_noabs, "taa": tr, "spy": spy_r, "qqq": qqq_r,
    })
    yr_rets = ((1.0 + yr_df).resample("YE").prod() - 1.0) * 100.0
    yearly_rows = []
    for dt_y, row_y in yr_rets.tail(10).iterrows():
        yr_lbl = str(dt_y.year) + (" (YTD)" if dt_y.year == close_df.index[-1].year else "")
        cells = []
        for col in ("sec", "top2", "noabs", "taa", "spy", "qqq"):
            v = float(row_y[col])
            cc = "pos" if v > 0 else ("danger" if v < 0 else "")
            cells.append(f"<td class='{cc}'>{v:+.1f}%</td>")
        yearly_rows.append(f"<tr><td><b>{yr_lbl}</b></td>{''.join(cells)}</tr>")

    if len(sr_sec) > 756 + 126:
        sh_e = float((sr_sec.iloc[:-756].mean() / sr_sec.iloc[:-756].std()) * np.sqrt(252.0))
        sh_r = float((sr_sec.iloc[-756:].mean() / sr_sec.iloc[-756:].std()) * np.sqrt(252.0))
        consistency_note = (
            f"* Sector v1.0 기간 일관성: 이전 OOS 샤프 <b>{sh_e:.2f}</b> vs 최근 3년 샤프 <b>{sh_r:.2f}</b> | "
            f"현재 낙폭 지속: {st_sec['cur_dd_days']}거래일 (합산 50:50: {st_b50['cur_dd_days']}거래일)"
        )
    else:
        consistency_note = f"* Sector v1.0 현재 낙폭 지속: {st_sec['cur_dd_days']}거래일"

    eq_df = pd.DataFrame({
        "sec": st_sec["equity"] * 100.0,
        "top2": st_top2["equity"] * 100.0,
        "noabs": st_noabs["equity"] * 100.0,
        "b50": st_b50["equity"] * 100.0,
        "qqq": st_qqq["equity"] * 100.0,
        "spy": st_spy["equity"] * 100.0,
    }).resample("W-FRI").last().dropna()
    chart_payload = {
        "labels": [d.strftime("%Y-%m-%d") for d in eq_df.index],
        "sec": [round(float(x), 2) for x in eq_df["sec"]],
        "top2": [round(float(x), 2) for x in eq_df["top2"]],
        "noabs": [round(float(x), 2) for x in eq_df["noabs"]],
        "b50": [round(float(x), 2) for x in eq_df["b50"]],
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
        .replace("__SCAN_ROWS__", "".join(scan_rows))
        .replace("__SHY_BENCH_NOTE__", shy_bench_note)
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
        f"Generated {out_path} (Sector {MODEL_VERSION}) | LookAhead={la['passed']} | "
        f"Ens6 CAGR={st_sec['cagr']:+.2f}% Sharpe={st_sec['sharpe']:.2f} MDD={st_sec['mdd']:.1f}% | "
        f"Top2 CAGR={st_top2['cagr']:+.2f}% Sharpe={st_top2['sharpe']:.2f} | "
        f"NoAbs CAGR={st_noabs['cagr']:+.2f}% Sharpe={st_noabs['sharpe']:.2f}"
    )


if __name__ == "__main__":
    main()
