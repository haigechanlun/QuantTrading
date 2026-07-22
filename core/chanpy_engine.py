from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


def _ensure_chanpy_on_path() -> str:
    """
    Make Vespa314/chan.py importable without committing vendor sources.

    Resolution order:
      1. CHANPY_PATH env var (directory containing ChanConfig.py)
      2. <repo>/vendor/chan_py  (local clone via scripts/setup_chanpy.sh)

    Returns the resolved library path.
    """
    # Python 3.9 compatibility: chan.py uses typing.Self (3.11+).
    # Patch it early so `from typing import Self` works during imports.
    import typing

    if not hasattr(typing, "Self"):
        typing.Self = typing.Any  # type: ignore[attr-defined]

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = []
    env_path = os.environ.get("CHANPY_PATH", "").strip()
    if env_path:
        candidates.append(os.path.expanduser(env_path))
    candidates.append(os.path.join(base_dir, "vendor", "chan_py"))

    vendor_path = None
    for path in candidates:
        if path and os.path.isfile(os.path.join(path, "ChanConfig.py")):
            vendor_path = path
            break

    if vendor_path is None:
        raise ModuleNotFoundError(
            "chan.py not found. Install it locally (not committed to this repo):\n"
            "  bash scripts/setup_chanpy.sh\n"
            "or set CHANPY_PATH to a directory that contains ChanConfig.py.\n"
            "Upstream: https://github.com/Vespa314/chan.py"
        )
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
    return vendor_path


@dataclass
class ChanPyEngineConfig:
    """
    A thin config wrapper around chan.py's CChanConfig.
    We keep it minimal here; you can expand later.
    """

    trigger_step: bool = False  # step-by-step realtime mode
    # BS point types we want (chan.py supports 1,1p,2,2s,3a,3b)
    bs_type: str = "1,1p,2,2s,3a,3b"


def _interval_to_kl_type(tf: str):
    _ensure_chanpy_on_path()
    from Common.CEnum import KL_TYPE  # type: ignore

    key = str(tf).strip()
    key_l = key.lower()

    # normalize common forms from our API/UI
    if key_l.endswith("m") and key_l[:-1].isdigit():
        key = key_l[:-1]
    elif key_l.endswith("h") and key_l[:-1].isdigit():
        key = str(int(key_l[:-1]) * 60)
    elif key in ("1D", "1d"):
        key = "1d"
    elif key in ("1W", "1w"):
        key = "1w"
    elif key in ("1M", "1m"):
        # NOTE: "1m" in our UI means 1 minute; month is passed as "1M"
        key = "1M" if key == "1M" else "1"

    if key in ("240", "4h", "4H"):
        raise ValueError(
            "chan.py has no native 4H KL_TYPE; refusing silent remap to 60m. "
            "Resample externally or analyze on a supported TF (15/30/60/1d)."
        )

    m = {
        "1": KL_TYPE.K_1M,
        "3": KL_TYPE.K_3M,
        "5": KL_TYPE.K_5M,
        "15": KL_TYPE.K_15M,
        "30": KL_TYPE.K_30M,
        "60": KL_TYPE.K_60M,
        "1d": KL_TYPE.K_DAY,
        "1w": KL_TYPE.K_WEEK,
        "1M": KL_TYPE.K_MON,
    }
    return m.get(key, KL_TYPE.K_15M)


def _to_ctime(ts: pd.Timestamp):
    _ensure_chanpy_on_path()
    from Common.CTime import CTime  # type: ignore

    if not isinstance(ts, pd.Timestamp):
        ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        # chan.py treats time as naive local-ish; keep wall-clock.
        ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)
    return CTime(ts.year, ts.month, ts.day, ts.hour, ts.minute, int(getattr(ts, "second", 0) or 0))


def filter_valid_ohlcv_bars(df: pd.DataFrame, *, min_rows: int = 50) -> pd.DataFrame:
    """
    剔除 open/high/low/close 为零或缺失的 K 线（A 股停牌、复权脏数据等），避免 chan.py 中枢计算除零。
    """
    d = df.copy()
    for col in ("open", "high", "low", "close"):
        if col not in d.columns:
            raise ValueError(f"DataFrame 缺少列 {col}")
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if "volume" in d.columns:
        d["volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0)
    mask = (
        d["open"].notna()
        & (d["open"] > 0)
        & d["high"].notna()
        & (d["high"] > 0)
        & d["low"].notna()
        & (d["low"] > 0)
        & d["close"].notna()
        & (d["close"] > 0)
        & (d["high"] >= d["low"])
    )
    out = d.loc[mask].reset_index(drop=True)
    if len(out) < min_rows:
        raise ValueError(
            f"有效 K 线 {len(out)} 根，少于 {min_rows}（可能含大量零价/停牌/脏数据）"
        )
    return out


def _build_ckline_list(df: pd.DataFrame, tf: str, conf: ChanPyEngineConfig):
    _ensure_chanpy_on_path()
    from ChanConfig import CChanConfig  # type: ignore
    from Common.CEnum import DATA_FIELD  # type: ignore
    from KLine.KLine_List import CKLine_List  # type: ignore
    from KLine.KLine_Unit import CKLine_Unit  # type: ignore

    cfg = CChanConfig(
        {
            "trigger_step": bool(conf.trigger_step),
            "bs_type": str(conf.bs_type),
        }
    )

    kl_type = _interval_to_kl_type(tf)
    kl_list = CKLine_List(kl_type, conf=cfg)

    # Required cols: time/open/high/low/close (+ volume optional)
    d = df.copy()
    d["time"] = pd.to_datetime(d["time"])
    if "volume" not in d.columns:
        d["volume"] = 0.0

    for i, row in enumerate(d.itertuples(index=False)):
        # row fields depend on DataFrame order; use dict access for safety
        ts = pd.Timestamp(getattr(row, "time"))
        kl_dict = {
            DATA_FIELD.FIELD_TIME: _to_ctime(ts),
            DATA_FIELD.FIELD_OPEN: float(getattr(row, "open")),
            DATA_FIELD.FIELD_HIGH: float(getattr(row, "high")),
            DATA_FIELD.FIELD_LOW: float(getattr(row, "low")),
            DATA_FIELD.FIELD_CLOSE: float(getattr(row, "close")),
            DATA_FIELD.FIELD_VOLUME: float(getattr(row, "volume", 0.0) or 0.0),
        }
        klu = CKLine_Unit(kl_dict, autofix=True)
        klu.set_idx(i)
        klu.kl_type = kl_type
        kl_list.add_single_klu(klu)

    # In non-step mode, we need one final calc pass.
    if not kl_list.step_calculation:
        try:
            kl_list.cal_seg_and_zs()
        except ZeroDivisionError as e:
            raise ValueError("chan.py 计算异常（笔/中枢价格为零，请检查 K 线数据）") from e

    return kl_list


def _bsp_to_signal(bsp, source: str = "bi") -> List[Dict[str, Any]]:
    """
    Map chan.py BSP types to our frontend/API signal schema.
    """
    from Common.CEnum import BSP_TYPE  # type: ignore

    # bsp.type is List[BSP_TYPE]
    out = []
    is_buy = bool(getattr(bsp, "is_buy"))
    kidx = int(getattr(getattr(bsp, "klu"), "idx"))
    price = float(getattr(getattr(bsp, "klu"), "close"))
    time_str = str(getattr(getattr(bsp, "klu"), "time"))
    sure = bool(getattr(getattr(bsp, "bi", None), "is_sure", True))

    def _mk(t: str, desc: str, conf: float, inferred: bool) -> Dict[str, Any]:
        if source == "seg":
            desc = f"{desc}[线段]"
        return {
            "type": t,
            "price": price,
            "kline_index": kidx,
            "time": time_str,
            "beijing_time": time_str,
            "confidence": conf,
            "description": desc,
            "inferred": inferred,
        }

    for tp in list(getattr(bsp, "type") or []):
        # Normalize
        v = tp.value if isinstance(tp, BSP_TYPE) else str(tp)
        if v in ("1", "1p"):
            base = "first_buy" if is_buy else "first_sell"
            if sure:
                out.append(_mk(base, f"第一类{'买' if is_buy else '卖'}点({v})", 0.7, inferred=False))
            else:
                out.append(_mk(f"{base}_potential", f"潜在第一类{'买' if is_buy else '卖'}点({v})", 0.35, inferred=True))
        elif v in ("2", "2s"):
            base = "second_buy" if is_buy else "second_sell"
            if sure:
                out.append(_mk(base, f"第二类{'买' if is_buy else '卖'}点({v})", 0.6, inferred=False))
            else:
                out.append(_mk(f"{base}_potential", f"潜在第二类{'买' if is_buy else '卖'}点({v})", 0.30, inferred=True))
        elif v in ("3a", "3b"):
            base = "third_buy" if is_buy else "third_sell"
            if sure:
                out.append(_mk(base, f"第三类{'买' if is_buy else '卖'}点({v})", 0.8, inferred=False))
            else:
                out.append(_mk(f"{base}_potential", f"潜在第三类{'买' if is_buy else '卖'}点({v})", 0.40, inferred=True))
    return out


def analyze_chanpy(df: pd.DataFrame, tf: str = "15", conf: Optional[ChanPyEngineConfig] = None) -> Dict[str, Any]:
    """
    Analyze with Vespa314/chan.py engine and return a payload compatible with our web frontend.
    """
    conf = conf or ChanPyEngineConfig()
    clean_df = filter_valid_ohlcv_bars(df, min_rows=50)
    kl_list = _build_ckline_list(clean_df, tf=tf, conf=conf)

    # Map bis
    bis = []
    for bi in kl_list.bi_list:
        try:
            s = int(bi.get_begin_klu().idx)
            e = int(bi.get_end_klu().idx)
            bis.append(
                {
                    "start_idx": s,
                    "end_idx": e,
                    "start_price": float(bi.get_begin_val()),
                    "end_price": float(bi.get_end_val()),
                    "direction": "UP" if bi.is_up() else "DOWN",
                    "sure": bool(getattr(bi, "is_sure", True)),
                }
            )
        except Exception:
            continue

    # Map segments (chan.py seg_list is built from bi_list)
    segments = []
    try:
        for seg in kl_list.seg_list:
            try:
                s = int(seg.get_begin_klu().idx)
                e = int(seg.get_end_klu().idx)
                segments.append(
                    {
                        "start_idx": s,
                        "end_idx": e,
                        "start_price": float(seg.get_begin_val()),
                        "end_price": float(seg.get_end_val()),
                        "direction": "UP" if seg.is_up() else "DOWN",
                        "sure": bool(getattr(seg, "is_sure", True)),
                    }
                )
            except Exception:
                continue
    except Exception:
        segments = []

    # Map bis_lv2: keep existing frontend naming but use seg_list as "mid-level pen"
    bis_lv2 = []
    for seg in segments:
        bis_lv2.append(
            {
                "start_idx": int(seg["start_idx"]),
                "end_idx": int(seg["end_idx"]),
                "start_price": float(seg["start_price"]),
                "end_price": float(seg["end_price"]),
                "direction": str(seg["direction"]),
                "sure": bool(seg.get("sure", True)),
            }
        )

    # Map zhongshus (bi-level zs list)
    zhongshus = []
    for zs in kl_list.zs_list:
        try:
            zhongshus.append(
                {
                    "zd": float(zs.low),
                    "zg": float(zs.high),
                    "dd": float(zs.peak_low),
                    "gg": float(zs.peak_high),
                    "level": 1,
                    "start_idx": int(zs.begin.idx),
                    "end_idx": int(zs.end.idx),
                    "sure": bool(getattr(zs, "is_sure", True)),
                }
            )
        except Exception:
            continue

    # Map zhongshus_lv2: seg-level zs list (zs built on seg_list)
    zhongshus_lv2 = []
    try:
        for zs in kl_list.segzs_list:
            try:
                zhongshus_lv2.append(
                    {
                        "zd": float(zs.low),
                        "zg": float(zs.high),
                        "dd": float(zs.peak_low),
                        "gg": float(zs.peak_high),
                        "level": 2,
                        "start_idx": int(zs.begin.idx),
                        "end_idx": int(zs.end.idx),
                        "sure": bool(getattr(zs, "is_sure", True)),
                    }
                )
            except Exception:
                continue
    except Exception:
        zhongshus_lv2 = []

    # Buy/sell signals
    buy_signals: List[Dict[str, Any]] = []
    sell_signals: List[Dict[str, Any]] = []
    try:
        for bsp in kl_list.bs_point_lst.bsp_iter_v2():
            items = _bsp_to_signal(bsp, source="bi")
            for it in items:
                if "buy" in str(it.get("type", "")):
                    buy_signals.append(it)
                else:
                    sell_signals.append(it)
    except Exception:
        pass

    # Segment-level buy/sell points: treat as "lv2" signals, but keep in same lists for UI compatibility.
    try:
        for bsp in kl_list.seg_bs_point_lst.bsp_iter_v2():
            items = _bsp_to_signal(bsp, source="seg")
            for it in items:
                if "buy" in str(it.get("type", "")):
                    buy_signals.append(it)
                else:
                    sell_signals.append(it)
    except Exception:
        pass

    # Sort by kline index
    buy_signals.sort(key=lambda s: int(s.get("kline_index") or 0))
    sell_signals.sort(key=lambda s: int(s.get("kline_index") or 0))

    # Current price
    try:
        current_price = float(df["close"].iloc[-1])
    except Exception:
        current_price = None

    return {
        "bis": bis,
        "bis_lv2": bis_lv2,
        "segments": segments,
        "zhongshus": zhongshus,
        "zhongshus_raw": [],
        "zhongshus_lv2": zhongshus_lv2,
        "zhongshus_lv2_raw": [],
        "buy_signals": buy_signals,
        "sell_signals": sell_signals,
        "current_price": current_price,
        "engine": "chanpy",
    }

