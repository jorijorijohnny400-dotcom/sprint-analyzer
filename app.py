import base64
import gc
import html
import os
import tempfile

import streamlit as st

# engine は cv2 / mediapipe を関数内で遅延インポートするため、起動時にフリーズしない
import engine

st.set_page_config(
    page_title="スプリントバイオメカニクス解析システム",
    page_icon="🏃‍♂️",
    layout="wide",
)

# ----------------------------------------------------------------------
# 固定設定（画面からは変更しない）
# ----------------------------------------------------------------------
PREVIEW_WIDTH = 640      # 解析時の横幅（メモリ対策で自動縮小）
STRICTNESS = "緩い"       # ターゲット追跡の厳しさ（常に「緩い」）
MAX_STEPS = 3            # ロックした走者の最初の何歩分の接地を解析するか
MODEL_KIND = "full"      # 姿勢推定モデル（取得できなければ自動で lite にフォールバック）

# Streamlit の版による引数の違いを吸収（新しい版は width="stretch"、古い版は use_container_width=True）
try:
    _ver = tuple(int(x) for x in st.__version__.split(".")[:2])
except Exception:
    _ver = (0, 0)
STRETCH = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}


# ----------------------------------------------------------------------
# 見た目（Apple 風のシンプルなデザイン）— 表示だけを変える。解析の動作には関わらない
# ----------------------------------------------------------------------
_LIGHT_VARS = """
  --bg:#f5f5f7; --card:#ffffff; --fill:rgba(120,120,128,.10); --fill-2:rgba(120,120,128,.16);
  --line:rgba(0,0,0,.07); --ink:#1d1d1f; --ink-2:#6e6e73;
  --accent:#0071e3; --accent-hover:#0077ed;
  --ok:#248a3d; --ok-bg:rgba(52,199,89,.14); --warn:#b25000; --warn-bg:rgba(255,149,0,.14);
  --shadow:0 1px 2px rgba(0,0,0,.04), 0 6px 20px rgba(0,0,0,.05);
"""
_DARK_VARS = """
  --bg:#000000; --card:#1c1c1e; --fill:rgba(120,120,128,.20); --fill-2:rgba(120,120,128,.28);
  --line:rgba(255,255,255,.08); --ink:#f5f5f7; --ink-2:#98989d;
  --accent:#0a84ff; --accent-hover:#409cff;
  --ok:#30d158; --ok-bg:rgba(48,209,88,.16); --warn:#ff9f0a; --warn-bg:rgba(255,159,10,.16);
  --shadow:0 1px 2px rgba(0,0,0,.4);
"""

_BASE_CSS = """
/* ---- 全体 ---- */
html, body, .stApp{
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Hiragino Sans","Hiragino Kaku Gothic ProN","Noto Sans JP","Yu Gothic",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;
}
.stApp{ background:var(--bg); }
[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main, [data-testid="stHeader"]{ background:transparent; }
[data-testid="stMainBlockContainer"], .block-container{ max-width:1120px; padding-top:1.9rem; padding-bottom:1rem; }
footer, [data-testid="stFooter"]{ visibility:hidden; }
[data-testid="stHeaderActionElements"]{ display:none; }

/* ---- 文字 ---- */
.stApp, .stApp p, .stApp li, .stApp label, .stApp span,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"]{ color:var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *, .sub{ color:var(--ink-2) !important; }
h1{ font-size:2.3rem !important; font-weight:700 !important; letter-spacing:-.025em !important; line-height:1.15 !important; padding:0 !important; }
h2{ font-size:1.3rem !important; font-weight:650 !important; letter-spacing:-.015em !important; margin-top:1.2rem !important; padding-bottom:.15rem !important; }
.sub{ font-size:1rem; line-height:1.6; margin:.35rem 0 1.2rem; }
h1, h2, .sub, .card-title, .res-title{ word-break:auto-phrase; text-wrap:pretty; }

/* ---- カード（枠付きコンテナ） ---- */
div[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--card) !important; border:1px solid var(--line) !important;
  border-radius:18px !important; box-shadow:var(--shadow); padding:.3rem .45rem;
}
.card-title{ display:flex; align-items:center; gap:.55rem; font-weight:650; font-size:1rem; margin:.1rem 0 .15rem; color:var(--ink); }
.card-title .chip{
  display:inline-flex; align-items:center; justify-content:center; width:1.45rem; height:1.45rem; border-radius:50%;
  font-size:.75rem; font-weight:700; color:#fff; background:var(--accent);
}

/* ---- ボタン ---- */
.stButton > button, .stDownloadButton > button, [data-testid^="stBaseButton"], [data-testid="stPopover"] button{
  border-radius:999px !important; min-height:2.6rem; padding:.45rem 1.2rem; font-weight:600;
  background:var(--fill) !important; color:var(--accent) !important; border:none !important; box-shadow:none !important;
  transition:background .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid^="stBaseButton"]:hover,
[data-testid="stPopover"] button:hover{ background:var(--fill-2) !important; }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible{ outline:3px solid color-mix(in srgb, var(--accent) 45%, transparent) !important; outline-offset:2px; }
.stButton > button *, .stDownloadButton > button *, [data-testid^="stBaseButton"] *, [data-testid="stPopover"] button *{ color:inherit !important; }
.stButton > button p, .stDownloadButton > button p, [data-testid^="stBaseButton"] p, [data-testid="stPopover"] button p{ font-weight:600; }
.stButton > button:disabled, [data-testid^="stBaseButton"]:disabled{ opacity:.4; }
[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"]{
  background:var(--accent) !important; color:#fff !important; min-height:3rem; font-size:1.02rem;
}
[data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover{ background:var(--accent-hover) !important; }
[data-testid="stBaseButton-primary"] p, .stButton > button[kind="primary"] p{ color:#fff !important; }

/* ---- アップロード ---- */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"]{
  background:var(--card) !important; border:1.5px dashed var(--fill-2) !important; border-radius:18px !important;
  box-shadow:var(--shadow); padding:1.4rem 1.3rem;
}
[data-testid="stFileUploader"] small, [data-testid="stFileUploaderDropzoneInstructions"] *{ color:var(--ink-2) !important; }

/* ---- スライダー・ラジオ（標準の赤を色相回転で青に寄せる） ---- */
[data-testid="stSlider"], [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child{ filter:hue-rotate(212deg) saturate(1.15); }
[data-testid="stSliderThumbValue"]{ font-weight:650; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"]{ color:var(--ink-2) !important; }

/* ---- メッセージ・進捗 ---- */
[data-testid="stAlert"]{ border-radius:14px !important; border:none !important; background:var(--fill) !important; }
[data-testid="stAlert"] *{ color:var(--ink) !important; }
[data-testid="stProgress"] > div > div{ border-radius:999px; background:var(--fill) !important; height:.5rem; }
[data-testid="stProgress"] > div > div > div{ border-radius:999px; background:var(--accent) !important; }
hr{ border:none; height:1px; background:var(--line) !important; margin:1.4rem 0 !important; }

/* ---- 画像 ---- */
[data-testid="stImage"] img{ border-radius:14px; }

/* ---- 凡例 ---- */
.legend{ display:flex; flex-wrap:wrap; gap:.45rem; margin:.65rem 0 .2rem; }
.legend span{ display:inline-flex; align-items:center; gap:.45rem; padding:.3rem .75rem; border-radius:999px; font-size:.84rem; background:var(--fill); color:var(--ink); }
.legend i{ width:.7rem; height:.7rem; border-radius:50%; display:inline-block; }
.legend .o{ background:#ff8c00; } .legend .g0{ background:#a1a1a6; } .legend .g1{ background:#34c759; } .legend .r{ background:#ff3b30; } .legend .y{ background:transparent; box-shadow:inset 0 0 0 2px #ffcc00; }

/* ---- 結果ページ ---- */
.res-title{ font-size:1.9rem; font-weight:700; letter-spacing:-.022em; line-height:1.2; color:var(--ink); }
.res-sub{ font-size:.92rem; color:var(--ink-2); margin-top:.25rem; }
.st-key-res_actions button{ padding-left:.6rem !important; padding-right:.6rem !important; }
.step-row{
  display:grid; grid-template-columns:minmax(0,420px) minmax(0,1fr); gap:18px; align-items:center;
  background:var(--card); border:1px solid var(--line); border-radius:18px; box-shadow:var(--shadow);
  padding:8px 14px 8px 8px; margin:0 0 7px;
}
.shots{ display:grid; grid-template-columns:1fr 1fr; gap:6px; }
.shots figure{ margin:0; }
.shots img{ width:100%; display:block; border-radius:10px; }
.shots .noimg{ aspect-ratio:16/9; border-radius:10px; background:var(--fill); }
.shots figcaption{ font-size:.72rem; color:var(--ink-2); margin-top:.2rem; text-align:center; }
.step-head{ display:flex; align-items:baseline; gap:.6rem; margin-bottom:.4rem; }
.step-no{ font-size:1.05rem; font-weight:700; letter-spacing:-.01em; color:var(--ink); }
.step-meta{ font-size:.82rem; color:var(--ink-2); }
.metrics{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:7px; }
.metric{ background:var(--fill); border-radius:12px; padding:.4rem .6rem .45rem; }
.m-name{ font-size:.76rem; font-weight:600; color:var(--ink); }
.m-ideal{ font-size:.68rem; color:var(--ink-2); }
.m-line{ display:flex; flex-wrap:wrap; align-items:center; gap:.2rem .45rem; margin:.15rem 0 .05rem; }
.m-value{ font-size:1.3rem; font-weight:700; letter-spacing:-.02em; line-height:1.2; color:var(--ink); font-variant-numeric:tabular-nums; }
.m-sub{ font-size:.68rem; color:var(--ink-2); }
.advice{ margin-top:.45rem; font-size:.76rem; line-height:1.55; color:var(--ink-2); }
.advice b{ color:var(--ink); font-weight:600; }
.pill{ display:inline-block; padding:.08rem .5rem; border-radius:999px; font-size:.7rem; font-weight:650; }
.pill.ok{ background:var(--ok-bg); color:var(--ok); } .pill.warn{ background:var(--warn-bg); color:var(--warn); }

@media (max-width:760px){
  h1{ font-size:1.8rem !important; }
  [data-testid="stMainBlockContainer"], .block-container{ padding-left:1rem; padding-right:1rem; padding-top:1.6rem; }
  .step-row{ grid-template-columns:1fr; padding:10px; }
  .metrics{ grid-template-columns:1fr 1fr; }
}
@media (prefers-reduced-motion:reduce){ *{ transition:none !important; } }
"""


def _theme_mode():
    """いまの Streamlit のテーマ（light/dark）。取れない場合は None（OS の設定に従う）。"""
    try:
        t = st.context.theme.type
        if t in ("light", "dark"):
            return t
    except Exception:
        pass
    return None


def inject_css():
    mode = _theme_mode()
    if mode == "dark":
        root = ":root{" + _DARK_VARS + "}"
    elif mode == "light":
        root = ":root{" + _LIGHT_VARS + "}"
    else:
        root = ":root{" + _LIGHT_VARS + "} @media (prefers-color-scheme: dark){:root{" + _DARK_VARS + "}}"
    st.markdown("<style>" + root + _BASE_CSS + "</style>", unsafe_allow_html=True)


def card_title(letter, text):
    st.markdown(f'<div class="card-title"><span class="chip">{letter}</span><span>{text}</span></div>',
                unsafe_allow_html=True)


def keyed_container(key):
    """key 付きのコンテナ（CSS で隠すため）。古い Streamlit では普通のコンテナ。"""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


def columns(spec, **kw):
    try:
        return st.columns(spec, **kw)
    except TypeError:
        kw.pop("vertical_alignment", None)
        return st.columns(spec, **kw)


inject_css()

# app.py と engine.py は対で更新する必要がある。古い engine.py のままなら、エラーの代わりに対処方法を表示
REQUIRED_ENGINE_VERSION = 9
_ENGINE_OK = getattr(engine, "ENGINE_VERSION", 0) >= REQUIRED_ENGINE_VERSION
if not _ENGINE_OK:
    st.error("engine.py が古いバージョンのままです。GitHub の engine.py を最新のものに差し替えてから、"
             "右下の「Manage app」→「Reboot app」でアプリを再起動してください。")
    st.stop()
ROT_MAX = getattr(engine, "TRUNK_ROTATION_GOOD_MAX", 5)   # 体幹の回転の目安（度）

# ページ（setup = 設定と解析 / result = 診断結果）
# 結果ページでは設定用のスライダーを表示しないため、値が消えないよう明示的に保持する
for _k in ("start_f", "ground_y", "tol", "manual_ground"):
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]
if st.session_state.get("page") == "result" and not st.session_state.get("result"):
    st.session_state["page"] = "setup"
on_result = st.session_state.get("page") == "result"


# ----------------------------------------------------------------------
# キャッシュ付きフレーム取得 + 人物検出 (プレビュー用)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=8)
def cached_frame_people(path, idx, kind=MODEL_KIND):
    frame = engine.read_frame(path, idx, PREVIEW_WIDTH)
    if frame is None:
        return None, []
    return frame, engine.detect_people_image(frame, kind)


def discard_video():
    p = st.session_state.get("video_path")
    if p and os.path.exists(p):
        os.remove(p)
    for k in ("video_path", "video_id", "video_name", "info", "result", "page", "start_f", "ground_y", "tol",
              "target_no"):
        st.session_state.pop(k, None)
    cached_frame_people.clear()
    gc.collect()


def discard_and_reset_uploader():
    """破棄ボタン用: データを消し、アップロード欄も空に戻す（残ったファイルが再保存されないように）。"""
    discard_video()
    st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1


def release_upload(uploaded):
    """一時ファイルに保存した動画を、Streamlit 内部のメモリからも削除する。
    （Streamlit はアップロード欄を空にしても、セッションが終わるまで動画データを保持し続けるため）"""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        ctx = get_script_run_ctx()
        if ctx is not None and getattr(uploaded, "file_id", None):
            ctx.uploaded_file_mgr.remove_file(ctx.session_id, uploaded.file_id)
    except Exception:
        pass   # 内部の仕組みが変わっていても、解析自体は続けられる


def go_setup():
    st.session_state["page"] = "setup"


def go_result():
    st.session_state["page"] = "result"


# ----------------------------------------------------------------------
# ステップ1: アップロード
# 動画は一時ファイルに保存したら、アップロード欄を空にしてメモリから手放す（メモリ上限対策）
# ----------------------------------------------------------------------
has_video = bool(st.session_state.get("video_path")) and os.path.exists(st.session_state["video_path"])
if not has_video:
    on_result = False
    st.session_state.pop("page", None)

if not on_result:
    st.title("スプリント バイオメカニクス 診断システム")
    st.markdown('<p class="sub">横から撮影したスプリント動画をアップロードし、'
                'ラルフ・マンのエリート基準に基づいた動作解析を行います。</p>', unsafe_allow_html=True)
    st.header("① 動画を選ぶ")

if not has_video:
    uploaded = st.file_uploader("スプリント動画 (.mp4, .mov)", type=["mp4", "mov"], label_visibility="collapsed",
                                key=f"uploader_{st.session_state.get('uploader_n', 0)}")
    if uploaded is None:
        st.info("横から撮影した走りの動画をアップロードしてください。")
        st.stop()
    discard_video()
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tf.write(uploaded.getbuffer())
    tf.close()
    st.session_state["video_path"] = tf.name
    st.session_state["video_name"] = uploaded.name
    release_upload(uploaded)
    del uploaded
    st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1   # アップロード欄を空にする
    try:
        st.session_state["info"] = engine.get_video_info(tf.name)
    except Exception as e:
        discard_video()
        st.error(str(e))
        st.stop()
    gc.collect()
    st.rerun()

path = st.session_state["video_path"]
info = st.session_state["info"]
n_frames = info["frames"]
fps = info["fps"]
last = n_frames - 1


# ----------------------------------------------------------------------
# 結果ページ（解析が終わると自動でこのページに切り替わる）
# ----------------------------------------------------------------------
_LEG = {"Right": "右脚", "Left": "左脚"}


def _pill(ev):
    label = ev[ev.find("(") + 1:ev.rfind(")")] if "(" in ev and ")" in ev else ev
    cls = "ok" if ev.startswith("ELITE") else "warn"
    return f'<span class="pill {cls}">{html.escape(label)}</span>'


def _metric(name, ideal, value, ev=None, sub=""):
    pill = _pill(ev) if ev else ""
    sub_html = f'<div class="m-sub">{html.escape(sub)}</div>' if sub else ""
    return (f'<div class="metric"><div class="m-name">{name}</div><div class="m-ideal">{ideal}</div>'
            f'<div class="m-line"><span class="m-value">{value}</span>{pill}</div>{sub_html}</div>')


def _advice(s):
    """基準を外れた項目だけ、原因とドリルを1行ずつ。"""
    items = [("膝", s["knee_res"], s["knee_drill"]), ("体幹", s["trunk_res"], s["trunk_drill"]),
             ("体幹の回転", s["rot_res"], s["rot_drill"])]
    lines = [f"<b>{n}</b>　{html.escape(c)} → <b>ドリル</b> {html.escape(d)}" for n, c, d in items if c]
    if not lines:
        return '<div class="advice">膝角度・体幹・体幹の回転は、すべてエリート基準の範囲内です</div>'
    return '<div class="advice">' + "<br>".join(lines) + "</div>"


def _shot(jpg, label):
    img = (f'<img alt="{label}" src="data:image/jpeg;base64,{base64.b64encode(jpg).decode()}">'
           if jpg else '<div class="noimg"></div>')
    return f"<figure>{img}<figcaption>{label}</figcaption></figure>"


def _step_row(s, jpg_td, jpg_to):
    sep = "—" if s.get("knee_sep") is None else f'{s["knee_sep"]}%'
    return (
        f'<div class="step-row"><div class="shots">'
        + _shot(jpg_td, f'着地 F{s["touchdown"]}') + _shot(jpg_to, f'離地 F{s["toeoff"]}')
        + '</div><div>'
        f'<div class="step-head"><span class="step-no">{s["step"]}歩目</span>'
        f'<span class="step-meta">{_LEG.get(s["leg"], s["leg"])}　着地 F{s["touchdown"]} → 離地 F{s["toeoff"]}'
        f'　体幹 {s["trunk_td"]}° → {s["trunk_to"]}°</span></div>'
        f'<div class="metrics">'
        + _metric("膝角度（着地）", "基準 152〜155°", f'{s["knee_ang"]}°', s["knee_eval"])
        + _metric("体幹（離地）", "基準 約173°", f'{s["trunk_to"]}°', s["trunk_eval"])
        + _metric("体幹の回転", f"基準 {ROT_MAX}°以内", f'{s["trunk_rot"]}°', s["rot_eval"])
        + _metric("膝の離れ（着地）", "太もも長比・小さいほど良い", sep)
        + '</div>' + _advice(s) + '</div></div>'
    )


def render_result(res):
    ex = res["extras"]
    steps = ex.get("steps")

    head_l, head_r = columns([3, 2], vertical_alignment="center")
    with head_l:
        st.markdown('<div class="res-title">診断結果</div>'
                    '<div class="res-sub">ラルフ・マンの基準：膝（着地）152〜155°・体幹（離地）約173°'
                    f'・体幹の回転 {ROT_MAX}°以内'
                    '<br>体幹は胴体の傾き（直立 = 180°）。各歩の着地と離地で計測</div>',
                    unsafe_allow_html=True)
    with head_r, keyed_container("res_actions"):
        b1, b2, b3 = st.columns(3)
        b1.button("設定に戻る", on_click=go_setup, **STRETCH)
        b2.download_button("レポート保存", res["report"], file_name="sprint_report.md", **STRETCH)
        if ex.get("thumbs"):
            if hasattr(st, "popover"):
                try:
                    pop = b3.popover("追跡確認", **STRETCH)
                except TypeError:
                    pop = b3.popover("追跡確認")
                with pop:
                    if ex.get("lock_start") is not None:
                        st.caption(f"解析対象：最初にロックオンした走者 1名（フレーム {ex['lock_start']}〜"
                                   f"{ex['lock_end']}）。{ex.get('end_reason', '')}")
                    st.caption("解析した人の切り抜きです。同じ人が続いているか確認できます。")
                    st.image([t[1] for t in ex["thumbs"]], caption=[f"F{t[0]}" for t in ex["thumbs"]], width=80)
            else:
                with b3.expander("追跡確認"):
                    st.image([t[1] for t in ex["thumbs"]], caption=[f"F{t[0]}" for t in ex["thumbs"]], width=80)

    if steps and any(k not in steps[0] for k in ("trunk_to", "trunk_td", "trunk_rot", "rot_eval")):
        st.info("前のバージョンで解析した結果です。「設定に戻る」から、もう一度「動作解析を開始する」を押してください。")
        return
    if steps is None:
        # 古い engine.py の場合：従来どおりレポート文とキャプチャを表示
        st.markdown(res["report"])
        for c in ex.get("captures", []):
            st.image(c[-2], caption=c[-1], **STRETCH)
        return
    if not steps:
        st.warning("接地を検出できませんでした。「設定に戻る」から、解析を始める位置を見直すか、"
                   "地面を手動で指定してみてください。")
        return

    caps = {(c[0], c[1]): c[2] for c in ex.get("captures", []) if len(c) == 4}
    st.markdown("".join(_step_row(s, caps.get((s["step"], "td")), caps.get((s["step"], "to"))) for s in steps),
                unsafe_allow_html=True)


if on_result:
    render_result(st.session_state["result"])
    engine.trim_memory()
    st.stop()


# ----------------------------------------------------------------------
# 設定ページ
# ----------------------------------------------------------------------
with st.container(border=True):
    v1, v2 = columns([4, 1], vertical_alignment="center")
    v1.markdown(f"**{html.escape(st.session_state.get('video_name', '動画'))}**")
    v1.caption(f"{info['width']}×{info['height']} / {fps:.1f}fps / {n_frames}フレーム "
               f"（解析時は横幅{PREVIEW_WIDTH}pxに自動縮小します）")
    v2.button("別の動画を選ぶ", on_click=discard_and_reset_uploader, **STRETCH)

st.session_state.setdefault("start_f", 0)
st.session_state.setdefault("ground_y", 0.80)
st.session_state.setdefault("tol", 0.05)


def cb_find_first():
    with st.spinner("最初に人が映るフレームを探しています..."):
        f = engine.find_first_person_frame(path, 0, kind=MODEL_KIND)
    if f is None:
        st.session_state["_msg"] = ("warning", "人物を検出できませんでした。スライダーで手動で合わせてください。")
    else:
        st.session_state["start_f"] = int(f)
        st.session_state["_msg"] = ("success", f"フレーム {f} で最初の人物を検出し、解析の開始位置に設定しました。")


st.header("② 走者と地面の高さを合わせる")
st.caption("左のプレビューは「解析を始める位置」の画面です。この画面の内容どおりに解析されます。")

if st.session_state.get("_msg"):
    kind_msg, text_msg = st.session_state.pop("_msg")
    (st.success if kind_msg == "success" else st.warning)(text_msg)

left, right = st.columns([3, 2], gap="large")

# --- 右: 操作パネル ---
with right:
    with st.container(border=True):
        card_title("A", "解析を始める位置")
        st.slider("開始フレーム（走者が映った位置に合わせる）", 0, last, key="start_f")
        st.button("最初に人が映る位置を自動で探す", on_click=cb_find_first, **STRETCH)
        start_f = int(st.session_state["start_f"])
        st.caption(f"{start_f / fps:.2f}秒（フレーム {start_f}）から解析します。"
                   "走者がフレームアウトするか、最初の3歩の接地を取れた時点で自動的に終了します。")

# 開始フレームの人物検出
frame, people = cached_frame_people(path, start_f)

with right:
    with st.container(border=True):
        card_title("B", "解析する走者")
        target_point = None
        t_idx = None
        if frame is None:
            st.error("このフレームを読み込めませんでした。")
        elif not people:
            st.warning("この位置では人物が見つかりません。開始フレームを動かすか、上の自動検出ボタンを押してください。")
        else:
            if len(people) > 1:
                labels = [f"#{i + 1}（左から{i + 1}人目）" for i in range(len(people))]
                default_i = engine.default_target_index(people)
                if st.session_state.get("target_no", None) is None or st.session_state["target_no"] >= len(people):
                    st.session_state["target_no"] = default_i
                sel = st.radio("追跡する人を選んでください（選んだ1人だけを追います）", labels,
                               index=st.session_state["target_no"])
                t_idx = labels.index(sel)
                st.session_state["target_no"] = t_idx
            else:
                t_idx = 0
                st.success("この走者 1人を追跡します。")
            target_point = engine.person_center(people[t_idx])

    with st.container(border=True):
        card_title("C", "地面")
        manual = st.checkbox("地面の高さを手動で指定する", key="manual_ground")
        if manual:
            st.slider("緑のラインを、走者の足元の高さに合わせる", 0.30, 0.99, step=0.005, key="ground_y")
            st.slider("接地とみなす幅（広いほど接地を拾いやすい）", 0.02, 0.15, step=0.005, key="tol")
        else:
            st.caption("地面は、解析中に走者のかかと・つま先の動きから自動で見つけます。"
                       "うまく接地が取れないときだけ、手動で指定してください。")

manual = bool(st.session_state.get("manual_ground"))
ground_y = st.session_state["ground_y"] if manual else None   # None = 自動検出
tol = st.session_state["tol"]

# --- 左: プレビュー ---
with left:
    if frame is not None:
        img = engine.render_preview(frame, people, t_idx, ground_y, tol, start_f, None)
        st.image(img, **STRETCH)
        legend = ('<span><i class="o"></i>オレンジ　追跡する走者</span>'
                  '<span><i class="g0"></i>グレー(IGNORE)　無視する人</span>')
        if manual:
            legend += ('<span><i class="g1"></i>緑の帯　接地とみなす高さ</span>'
                       '<span><i class="r"></i>赤丸　帯に入った足首</span>')
        else:
            legend += '<span><i class="y"></i>黄色の輪　足首の位置</span>'
        st.markdown(f'<div class="legend">{legend}</div>', unsafe_allow_html=True)
        st.caption("各歩の着地と離地の瞬間で、膝角度・体幹（胴体の傾き）・体幹の回転・膝の離れを計測します。"
                   + ("足首が緑の帯に入っている間を「接地」とみなします。" if manual else ""))

# ----------------------------------------------------------------------
# ステップ3: 解析（終わったら結果ページへ）
# ----------------------------------------------------------------------
st.header("③ 解析する")
run = st.button("動作解析を開始する", type="primary", **STRETCH,
                disabled=(target_point is None))
if target_point is None:
    st.caption("走者が見つかると押せるようになります。")
elif st.session_state.get("result"):
    st.button("前回の結果を表示", on_click=go_result)

done = False
if run:
    bar = st.progress(0.0)
    try:
        out_path, report, ex = engine.analyze_sprint(
            path, ground_y, start_f, last, target_point, tol, PREVIEW_WIDTH, dry_run=False,
            progress_callback=lambda f, t: bar.progress(f, text=t),
            strictness=STRICTNESS, max_steps=MAX_STEPS, model=MODEL_KIND, write_video=False)
        if out_path and os.path.exists(out_path):
            os.remove(out_path)  # 解析動画は使わないので、万一作られても即削除
        st.session_state["result"] = {"report": report, "extras": ex}
        st.session_state["page"] = "result"
        done = True
    except Exception as e:
        st.error(f"解析中にエラーが発生しました: {e}")
    finally:
        bar.empty()
        gc.collect()
if done:
    st.rerun()

st.divider()
st.button("アップロード動画と解析データを破棄する", on_click=discard_and_reset_uploader)

engine.trim_memory()   # 使い終わったメモリを OS に返す（メモリ上限対策）
