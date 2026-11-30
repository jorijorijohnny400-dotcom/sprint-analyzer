import gc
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
# 見た目（Apple「リキッドグラス」風）— 表示だけを変える。解析の動作には一切関わらない
# ----------------------------------------------------------------------
_LIGHT_VARS = """
  --ink:#1d1d1f; --ink-2:rgba(29,29,31,.60);
  --glass:linear-gradient(150deg,rgba(255,255,255,.70),rgba(255,255,255,.30));
  --glass-flat:rgba(255,255,255,.46);
  --stroke:rgba(255,255,255,.85); --stroke-soft:rgba(255,255,255,.55);
  --hi:rgba(255,255,255,.95);
  --shadow:0 18px 50px rgba(64,84,150,.16), 0 2px 8px rgba(64,84,150,.08);
  --shadow-sm:0 6px 18px rgba(64,84,150,.14);
  --track:rgba(29,29,31,.12);
  --bg:radial-gradient(52rem 38rem at 6% -6%, #b6d9ff 0, transparent 62%),
       radial-gradient(46rem 36rem at 98% 2%, #e0cbff 0, transparent 60%),
       radial-gradient(50rem 38rem at 86% 104%, #ffd8c4 0, transparent 62%),
       radial-gradient(42rem 34rem at -4% 96%, #c2f2e3 0, transparent 62%),
       #eef2fb;
"""
_DARK_VARS = """
  --ink:#f5f5f7; --ink-2:rgba(245,245,247,.62);
  --glass:linear-gradient(150deg,rgba(255,255,255,.17),rgba(255,255,255,.05));
  --glass-flat:rgba(255,255,255,.08);
  --stroke:rgba(255,255,255,.26); --stroke-soft:rgba(255,255,255,.14);
  --hi:rgba(255,255,255,.34);
  --shadow:0 18px 56px rgba(0,0,0,.50), 0 2px 8px rgba(0,0,0,.30);
  --shadow-sm:0 6px 18px rgba(0,0,0,.40);
  --track:rgba(255,255,255,.18);
  --bg:radial-gradient(52rem 38rem at 6% -6%, #1d4ed8 0, transparent 62%),
       radial-gradient(46rem 36rem at 98% 2%, #7c3aed 0, transparent 60%),
       radial-gradient(50rem 38rem at 86% 104%, #be4b6b 0, transparent 62%),
       radial-gradient(42rem 34rem at -4% 96%, #0f766e 0, transparent 62%),
       #070b18;
"""

_BASE_CSS = """
:root{ --accent:#0a84ff; --accent-hi:#5ab0ff; --radius:26px; }

/* ---- 背景・全体 ---- */
html, body, .stApp{
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Hiragino Sans","Hiragino Kaku Gothic ProN","Noto Sans JP","Yu Gothic",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;
}
.stApp{ background:var(--bg); background-attachment:fixed; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], section.main{ background:transparent; }
[data-testid="stHeader"]{ background:transparent; }
[data-testid="stMainBlockContainer"], .block-container{
  max-width:1180px; padding-top:2.6rem; padding-bottom:5rem;
}
footer, [data-testid="stFooter"]{ visibility:hidden; }
[data-testid="stHeaderActionElements"]{ display:none; }

/* ---- 文字 ---- */
.stApp, .stApp p, .stApp li, .stApp label, .stApp span,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"]{ color:var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
[data-testid="stImageCaption"], .glass-sub{ color:var(--ink-2) !important; }
h1{ font-size:2.5rem !important; font-weight:700 !important; letter-spacing:-.028em !important; line-height:1.15 !important; padding:0 0 .2rem !important; }
h2{ font-size:1.45rem !important; font-weight:650 !important; letter-spacing:-.018em !important; margin-top:1.4rem !important; padding-bottom:.2rem !important; }
h3{ font-weight:650 !important; letter-spacing:-.012em !important; }
.glass-sub{ font-size:1.02rem; line-height:1.7; margin:.2rem 0 1.4rem; max-width:52rem; }
h1, h2, .glass-sub, .card-title{ word-break:auto-phrase; text-wrap:pretty; }

/* ---- ガラスのカード（枠付きコンテナ） ---- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]),
div[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--glass) !important;
  border:1px solid var(--stroke) !important;
  border-radius:var(--radius) !important;
  -webkit-backdrop-filter:blur(26px) saturate(185%);
  backdrop-filter:blur(26px) saturate(185%);
  box-shadow:inset 0 1.5px 0 var(--hi), inset 0 -1px 0 var(--stroke-soft), var(--shadow);
  padding:.35rem .5rem;
}
.card-title{ display:flex; align-items:center; gap:.6rem; font-weight:650; font-size:1.05rem; letter-spacing:-.01em; margin:.1rem 0 .2rem; color:var(--ink); }
.card-title .chip{
  display:inline-flex; align-items:center; justify-content:center; width:1.6rem; height:1.6rem; border-radius:50%;
  font-size:.82rem; font-weight:700; color:#fff;
  background:linear-gradient(180deg,var(--accent-hi),var(--accent));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.6), 0 3px 10px rgba(10,132,255,.35);
}

/* ---- ボタン ---- */
.stButton > button, .stDownloadButton > button, [data-testid^="stBaseButton"]{
  border-radius:999px !important; min-height:2.8rem; padding:.55rem 1.3rem; font-weight:600; letter-spacing:-.005em;
  background:var(--glass) !important; color:var(--ink) !important;
  border:1px solid var(--stroke) !important;
  -webkit-backdrop-filter:blur(18px) saturate(180%); backdrop-filter:blur(18px) saturate(180%);
  box-shadow:inset 0 1.5px 0 var(--hi), var(--shadow-sm) !important;
  transition:transform .18s ease, box-shadow .18s ease, filter .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid^="stBaseButton"]:hover{
  transform:translateY(-1px); filter:brightness(1.04);
  box-shadow:inset 0 1.5px 0 var(--hi), 0 12px 28px rgba(64,84,150,.20) !important;
}
.stButton > button:active, .stDownloadButton > button:active{ transform:scale(.985); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible{ outline:3px solid rgba(10,132,255,.55) !important; outline-offset:2px; }
.stButton > button p, .stDownloadButton > button p, [data-testid^="stBaseButton"] p{ color:inherit !important; font-weight:600; }
.stButton > button:disabled, [data-testid^="stBaseButton"]:disabled{ opacity:.45; transform:none; filter:none; }
[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"]{
  background:linear-gradient(180deg,#5ab0ff 0%,#0a84ff 100%) !important; color:#fff !important;
  border:1px solid rgba(255,255,255,.55) !important;
  box-shadow:inset 0 1.5px 0 rgba(255,255,255,.7), inset 0 -2px 6px rgba(0,60,160,.25), 0 14px 34px rgba(10,132,255,.38) !important;
  font-size:1.05rem; min-height:3.2rem;
}
[data-testid="stBaseButton-primary"] p, .stButton > button[kind="primary"] p{ color:#fff !important; }
[data-testid="stBaseButton-primary"]:disabled{ background:linear-gradient(180deg,#5ab0ff,#0a84ff) !important; }

/* ---- アップロード ---- */
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"]{
  background:var(--glass) !important; border:1.5px dashed rgba(10,132,255,.55) !important; border-radius:var(--radius) !important;
  -webkit-backdrop-filter:blur(22px) saturate(180%); backdrop-filter:blur(22px) saturate(180%);
  box-shadow:inset 0 1.5px 0 var(--hi), var(--shadow-sm); padding:1.6rem 1.4rem;
}
[data-testid="stFileUploader"] small, [data-testid="stFileUploaderDropzoneInstructions"] *{ color:var(--ink-2) !important; }
[data-testid="stFileUploaderFile"]{ border-radius:16px; background:var(--glass-flat); padding:.3rem .6rem; }

/* ---- スライダー・ラジオ ---- */
/* Streamlit 標準の赤いアクセントを、色相回転でシステムブルーに寄せる（テーマ設定を変えずに済む） */
[data-testid="stSlider"], [data-testid="stRadio"] [data-baseweb="radio"] > div:first-child{ filter:hue-rotate(212deg) saturate(1.15); }
[data-testid="stSlider"] [role="slider"]{
  background:#fff !important; border:1px solid rgba(0,0,0,.06) !important;
  box-shadow:0 3px 10px rgba(0,0,0,.28), inset 0 1px 0 #fff !important; height:1.45rem !important; width:1.45rem !important;
}
[data-testid="stSlider"] [role="slider"]:focus-visible{ outline:3px solid rgba(10,132,255,.55); outline-offset:2px; }
[data-testid="stSliderThumbValue"]{ font-weight:650; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"]{ color:var(--ink-2) !important; }
[data-testid="stRadio"] label[data-baseweb="radio"]{
  background:var(--glass-flat); border:1px solid var(--stroke-soft); border-radius:16px; padding:.5rem .9rem; margin:.15rem 0;
  -webkit-backdrop-filter:blur(12px); backdrop-filter:blur(12px);
}

/* ---- メッセージ・進捗 ---- */
[data-testid="stAlert"]{
  border-radius:20px !important; border:1px solid var(--stroke) !important;
  background:var(--glass-flat) !important;
  -webkit-backdrop-filter:blur(20px) saturate(180%); backdrop-filter:blur(20px) saturate(180%);
  box-shadow:inset 0 1.5px 0 var(--hi), var(--shadow-sm);
}
[data-testid="stAlert"] *{ color:var(--ink) !important; }
[data-testid="stProgress"] > div > div{ border-radius:999px; background:var(--track) !important; height:.55rem; }
[data-testid="stProgress"] > div > div > div{ border-radius:999px; background:linear-gradient(90deg,#5ab0ff,#0a84ff) !important; }
[data-testid="stExpander"]{
  border:1px solid var(--stroke) !important; border-radius:22px !important; background:var(--glass) !important;
  -webkit-backdrop-filter:blur(22px) saturate(180%); backdrop-filter:blur(22px) saturate(180%);
  box-shadow:inset 0 1.5px 0 var(--hi), var(--shadow-sm);
}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary{ border-radius:22px; }
hr{ border:none; height:1px; background:var(--stroke-soft) !important; margin:1.6rem 0 !important; }

/* ---- 画像・動画 ---- */
[data-testid="stImage"] img, [data-testid="stVideo"] video, .stVideo video{
  border-radius:20px; box-shadow:0 10px 34px rgba(30,40,90,.22);
}

/* ---- 凡例 ---- */
.legend{ display:flex; flex-wrap:wrap; gap:.5rem; margin:.7rem 0 .2rem; }
.legend span{
  display:inline-flex; align-items:center; gap:.5rem; padding:.34rem .8rem; border-radius:999px; font-size:.86rem; font-weight:550;
  background:var(--glass-flat); border:1px solid var(--stroke-soft); color:var(--ink);
  -webkit-backdrop-filter:blur(12px); backdrop-filter:blur(12px);
}
.legend i{ width:.8rem; height:.8rem; border-radius:50%; display:inline-block; box-shadow:inset 0 1px 0 rgba(255,255,255,.55); }
.legend .o{ background:#ff8c00; } .legend .g0{ background:#a1a1a6; } .legend .g1{ background:#30d158; } .legend .r{ background:#ff453a; }

@media (max-width:760px){
  h1{ font-size:1.9rem !important; }
  [data-testid="stMainBlockContainer"], .block-container{ padding-left:1rem; padding-right:1rem; padding-top:1.6rem; }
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


def inject_glass_css():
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


inject_glass_css()

st.title("スプリント バイオメカニクス 診断システム")
st.markdown('<p class="glass-sub">横から撮影したスプリント動画をアップロードし、'
            'ラルフ・マンのエリート基準に基づいた動作解析を行います。</p>', unsafe_allow_html=True)


# ----------------------------------------------------------------------
# キャッシュ付きフレーム取得 + 人物検出 (プレビュー用)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=24)
def cached_frame_people(path, idx, kind=MODEL_KIND):
    frame = engine.read_frame(path, idx, PREVIEW_WIDTH)
    if frame is None:
        return None, []
    return frame, engine.detect_people_image(frame, kind)


def discard_video():
    p = st.session_state.get("video_path")
    if p and os.path.exists(p):
        os.remove(p)
    for k in ("video_path", "video_id", "info", "result", "start_f", "ground_y", "tol", "target_no", "_ankle_y"):
        st.session_state.pop(k, None)
    cached_frame_people.clear()
    gc.collect()


def discard_and_reset_uploader():
    """破棄ボタン用: データを消し、アップロード欄も空に戻す（残ったファイルが再保存されないように）。"""
    discard_video()
    st.session_state["uploader_n"] = st.session_state.get("uploader_n", 0) + 1


# ----------------------------------------------------------------------
# ステップ1: アップロード
# ----------------------------------------------------------------------
st.header("① 動画を選ぶ")
uploaded = st.file_uploader("スプリント動画 (.mp4, .mov)", type=["mp4", "mov"], label_visibility="collapsed",
                            key=f"uploader_{st.session_state.get('uploader_n', 0)}")

if uploaded is None:
    if "video_path" in st.session_state:
        discard_video()
    st.info("横から撮影した走りの動画をアップロードしてください。")
    st.stop()

vid_id = f"{uploaded.name}-{uploaded.size}"
if st.session_state.get("video_id") != vid_id:
    discard_video()
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tf.write(uploaded.getbuffer())
    tf.close()
    st.session_state["video_path"] = tf.name
    st.session_state["video_id"] = vid_id
    try:
        st.session_state["info"] = engine.get_video_info(tf.name)
    except Exception as e:
        st.error(str(e))
        discard_video()
        st.stop()

path = st.session_state["video_path"]
info = st.session_state["info"]
n_frames = info["frames"]
fps = info["fps"]
last = n_frames - 1

st.caption(f"{info['width']}×{info['height']} / {fps:.1f}fps / {n_frames}フレーム "
           f"（解析時は横幅{PREVIEW_WIDTH}pxに自動縮小します）")

st.session_state.setdefault("start_f", 0)
st.session_state.setdefault("ground_y", 0.80)
st.session_state.setdefault("tol", 0.05)


# ----------------------------------------------------------------------
# コールバック
# ----------------------------------------------------------------------
def cb_find_first():
    with st.spinner("最初に人が映るフレームを探しています..."):
        f = engine.find_first_person_frame(path, 0, kind=MODEL_KIND)
    if f is None:
        st.session_state["_msg"] = ("warning", "人物を検出できませんでした。スライダーで手動で合わせてください。")
    else:
        st.session_state["start_f"] = int(f)
        st.session_state["_msg"] = ("success", f"フレーム {f} で最初の人物を検出し、解析の開始位置に設定しました。")


def cb_fit_ground():
    y = st.session_state.get("_ankle_y")
    if y is not None:
        st.session_state["ground_y"] = float(min(0.99, max(0.30, round(y, 3))))


# ----------------------------------------------------------------------
# ステップ2・3: 走者と接地ラインを合わせる（プレビュー = 解析の開始フレーム）
# ----------------------------------------------------------------------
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
        card_title("C", "地面の高さ（緑のライン）")
        st.slider("緑のラインを、走者の足元の高さに合わせる", 0.30, 0.99, step=0.005, key="ground_y")
        st.button("足首の高さに自動で合わせる", on_click=cb_fit_ground, **STRETCH,
                  disabled=(t_idx is None))
        st.slider("接地とみなす幅（広いほど接地を拾いやすい）", 0.02, 0.15, step=0.005, key="tol")

ground_y = st.session_state["ground_y"]
tol = st.session_state["tol"]

# --- 左: プレビュー ---
with left:
    if frame is not None:
        st.session_state["_ankle_y"] = engine.lowest_ankle_y(people[t_idx]) if t_idx is not None else None
        img = engine.render_preview(frame, people, t_idx, ground_y, tol, start_f, None)
        st.image(img, **STRETCH)
        st.markdown(
            '<div class="legend">'
            '<span><i class="o"></i>オレンジ　追跡する走者</span>'
            '<span><i class="g0"></i>グレー(IGNORE)　無視する人</span>'
            '<span><i class="g1"></i>緑の帯　接地とみなす高さ</span>'
            '<span><i class="r"></i>赤丸　帯に入った足首</span>'
            '</div>', unsafe_allow_html=True)
        st.caption("足首が緑の帯に入った瞬間を「接地」として判定します。"
                   "走者の足が着地する高さに、帯の中心の線が来るように調整してください。")

# ----------------------------------------------------------------------
# ステップ4: 解析
# ----------------------------------------------------------------------
st.header("③ 解析する")
run = st.button("動作解析を開始する", type="primary", **STRETCH,
                disabled=(target_point is None))
if target_point is None:
    st.caption("走者が見つかると押せるようになります。")

if run:
    bar = st.progress(0.0)
    try:
        out_path, report, ex = engine.analyze_sprint(
            path, ground_y, start_f, last, target_point, tol, PREVIEW_WIDTH, dry_run=False,
            progress_callback=lambda f, t: bar.progress(f, text=t),
            strictness=STRICTNESS, max_steps=MAX_STEPS, model=MODEL_KIND)
        video_bytes = None
        if out_path and os.path.exists(out_path):
            with open(out_path, "rb") as fh:
                video_bytes = fh.read()
            os.remove(out_path)  # 即座に削除
        st.session_state["result"] = {"report": report, "extras": ex, "video": video_bytes}
    except Exception as e:
        st.error(f"解析中にエラーが発生しました: {e}")
    finally:
        bar.empty()
        gc.collect()

res = st.session_state.get("result")
if res:
    ex = res["extras"]
    st.divider()
    st.header("④ 結果")
    with st.container(border=True):
        st.markdown(res["report"])
        st.download_button("レポートをダウンロード (.md)", res["report"], file_name="sprint_report.md")

    if ex["captures"]:
        st.markdown("#### 接地瞬間のキャプチャ")
        cols = st.columns(3)
        for i, (_, jpg, cap_text) in enumerate(ex["captures"]):
            cols[i % 3].image(jpg, caption=cap_text, **STRETCH)

    if ex.get("thumbs"):
        with st.expander("追跡確認（解析した人の切り抜き）— 同じ人が続いているか確認できます"):
            st.image([t[1] for t in ex["thumbs"]], caption=[f"F{t[0]}" for t in ex["thumbs"]], width=90)

    if res["video"]:
        st.markdown("#### 解析動画")
        if ex["playable"]:
            st.video(res["video"])
        else:
            st.caption("この環境のエンコーダーではブラウザ再生できない形式です。ダウンロードしてご確認ください。"
                       "（packages.txt に `ffmpeg` を追加するとブラウザで直接再生できます）")
        st.download_button("解析動画をダウンロード", res["video"], file_name="sprint_analysis.mp4",
                           mime="video/mp4")

st.divider()
st.button("アップロード動画と解析データを破棄する", on_click=discard_and_reset_uploader)
