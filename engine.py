"""スプリント バイオメカニクス解析エンジン (Streamlit Community Cloud 対応版)

- MediaPipe Tasks API (PoseLandmarker) を使用 (mp.solutions は使わない)
- cv2 / mediapipe は関数内で遅延インポート (起動時のフリーズ防止)
- フレームは横幅 max_width(既定640px) に縮小して処理し、メモリを節約
- 最初に映った (またはプレビューで指定した) 走者「1人だけ」をロックオンして追跡する

追跡の仕組み (元の mp.solutions.pose の内部トラッカーに相当するものを自前で実装):
  1. 前フレームの骨格の周辺だけを切り出して検出する (ROI追跡)。画面全体を毎回見ないので、
     近くに別の走者が並んでも、そちらへ乗り移りにくい。
  2. 検出された候補は「位置・体の大きさ・服の色(上半身/太もも)」がロック中の人と合うものだけ採用する。
  3. 合う人がいなければ「見失い」。一定時間続くか、画面端で消えたら解析を終了し、二度と再取得しない。
"""
import gc
import math
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request

import numpy as np

MODEL_URLS = {
    "lite": ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"),
    "full": ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task"),
}

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
]

# 追跡の厳しさ: app_thr = 服の色の違いの許容上限(0=同じ〜1=全く違う), lost_sec = 見失ってから終了するまでの秒数
STRICTNESS = {
    "緩い": {"app_thr": 0.65, "lost_sec": 0.5},
    "標準": {"app_thr": 0.55, "lost_sec": 0.3},
    "厳しい": {"app_thr": 0.45, "lost_sec": 0.25},
}

_IMG_LMS = {}
_IMG_LOCK = threading.Lock()


# ----------------------------------------------------------------------
# ラルフ・マン基準の評価ロジック (従来どおり)
# ----------------------------------------------------------------------
def _xy(p):
    if hasattr(p, "x"):
        return p.x, p.y
    return float(p[0]), float(p[1])


def calculate_angle(a, b, c):
    ax, ay = _xy(a)
    bx, by = _xy(b)
    cx, cy = _xy(c)
    radians = math.atan2(cy - by, cx - bx) - math.atan2(ay - by, ax - bx)
    angle = abs(radians * 180.0 / math.pi)
    if angle > 180.0:
        angle = 360 - angle
    return int(angle)


def evaluate_knee(angle):
    if 152 <= angle <= 155:
        return "ELITE (Ideal Range)", "", ""
    elif angle < 152:
        return "WARNING (Too Bent)", "エキセントリック筋力不足 (潰れ)", "デプスジャンプ、アンクルホップ"
    else:
        return "WARNING (Over-Stride)", "ハムストリングス・臀筋の引き戻し力不足", "ストレートレッグラン、Aスキップ"


def evaluate_hip(angle):
    if 170 <= angle <= 176:
        return "ELITE (Ideal Range)", "", ""
    elif angle < 170:
        return "WARNING (Leaned/Core Lock)", "腹圧・コアの固定力不足 (腰落ち)", "ウォールピストン、動的プランク"
    else:
        return "WARNING (Upright)", "体幹前面のホールド力不足", "シザースもも上げ"


# すねの角度（膝〜足首の線と地面＝画面の下辺と平行な線の角度。進行方向側から測る。垂直 = 90°）の理想範囲。
# ラルフ・マンの基準値を (下限, 上限) の度数で書き込むと評価が有効になる。例: SHANK_IDEAL_RANGE = (88, 95)
# None のままなら角度だけを表示し、評価はしない。
SHANK_IDEAL_RANGE = None


def shank_ideal_text():
    if SHANK_IDEAL_RANGE is None:
        return "未設定"
    return f"{SHANK_IDEAL_RANGE[0]}〜{SHANK_IDEAL_RANGE[1]}°"


def evaluate_shank(angle):
    """すねの角度の評価。原因・ドリルは従来の膝の評価と同じ対応:
    大きい（すねが後ろへ倒れ、足が体より前に着く）= オーバーストライド / 小さい（すねが前へ倒れる）= 潰れ。"""
    if SHANK_IDEAL_RANGE is None:
        return "未設定 (No Standard)", "", ""
    lo, hi = SHANK_IDEAL_RANGE
    if lo <= angle <= hi:
        return "ELITE (Ideal Range)", "", ""
    elif angle > hi:
        return "WARNING (Over-Stride)", "ハムストリングス・臀筋の引き戻し力不足", "ストレートレッグラン、Aスキップ"
    else:
        return "WARNING (Too Bent)", "エキセントリック筋力不足 (潰れ)", "デプスジャンプ、アンクルホップ"


# ----------------------------------------------------------------------
# 動画ユーティリティ
# ----------------------------------------------------------------------
def get_video_info(path):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(
            "動画を開けませんでした。iPhoneのHEVC(H.265)動画などは読み込めない場合があります。"
            "H.264のmp4に変換してお試しください。"
        )
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if fps <= 0 or fps > 240:
        fps = 30
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(fps),
        "frames": max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
    }
    cap.release()
    return info


def resize_frame(img, max_width=640):
    """横幅 max_width に縮小 (幅・高さは偶数に) し、連続メモリ配列にして返す。"""
    import cv2

    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        w, h = max_width, int(round(h * scale))
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    h2, w2 = img.shape[0] - img.shape[0] % 2, img.shape[1] - img.shape[1] % 2
    if (h2, w2) != img.shape[:2]:
        img = img[:h2, :w2]
    return np.ascontiguousarray(img)


def read_frame(path, idx, max_width=640):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("動画を開けませんでした。")
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, img = cap.read()
    cap.release()
    if not ok:
        return None
    return resize_frame(img, max_width)


def ensure_model(kind="full"):
    """モデル(.task)を /tmp に自動ダウンロード。full が取得できなければ lite にフォールバック。"""
    order = [kind, "lite"] if kind != "lite" else ["lite"]
    for k in order:
        path = os.path.join(tempfile.gettempdir(), f"pose_landmarker_{k}.task")
        if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
            return path
        try:
            tmp = path + ".part"
            urllib.request.urlretrieve(MODEL_URLS[k], tmp)
            os.replace(tmp, path)
            return path
        except Exception:
            if k == "lite":
                raise


# ----------------------------------------------------------------------
# PoseLandmarker (Tasks API)
# ----------------------------------------------------------------------
def _make_landmarker(video_mode, num_poses, kind="full"):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model(kind)),
        running_mode=mode,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _to_people(result):
    people = []
    for lms in result.pose_landmarks or []:
        arr = np.array(
            [[l.x, l.y, l.z, getattr(l, "visibility", 1.0) or 0.0] for l in lms],
            dtype=np.float32,
        )
        people.append(arr)
    return people


def _detect(landmarker, frame_bgr, ts_ms=None):
    import cv2
    import mediapipe as mp

    rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    if ts_ms is None:
        res = landmarker.detect(mp_img)
    else:
        res = landmarker.detect_for_video(mp_img, int(ts_ms))
    return _to_people(res)


def _get_img_landmarker(kind="full"):
    if kind not in _IMG_LMS:
        _IMG_LMS[kind] = _make_landmarker(video_mode=False, num_poses=5, kind=kind)
    return _IMG_LMS[kind]


def person_center(lms):
    idx = [11, 12, 23, 24]
    return float(lms[idx, 0].mean()), float(lms[idx, 1].mean())


def person_height(lms):
    ok = lms[:, 3] > 0.3
    if ok.sum() < 4:
        return 0.0
    ys = lms[ok, 1]
    return float(ys.max() - ys.min())


def person_quality(lms):
    return float(lms[[11, 12, 23, 24], 3].mean())


def lowest_ankle_y(lms):
    return float(max(lms[27, 1], lms[28, 1]))


def detect_people_image(frame_bgr, kind="full"):
    """プレビュー用の単一画像検出。左→右の順に並べて返す。"""
    with _IMG_LOCK:
        people = _detect(_get_img_landmarker(kind), frame_bgr)
    people = [p for p in people if person_quality(p) >= 0.3]
    people.sort(key=lambda p: person_center(p)[0])
    return people


def detect_people_roi(frame_bgr, box, kind="full", min_h=320):
    """画像の一部(box=x0,y0,x1,y1 ピクセル)だけを切り出して検出し、座標を元の画像基準(0〜1)に戻して返す。
    切り出しが小さい(遠くの走者)ときは min_h px まで拡大して検出精度を上げる。"""
    import cv2

    x0, y0, x1, y1 = box
    H, W = frame_bgr.shape[:2]
    crop = np.ascontiguousarray(frame_bgr[y0:y1, x0:x1])
    if crop.shape[0] < 16 or crop.shape[1] < 16:
        return []
    ch, cw = crop.shape[:2]
    crop_in = crop
    if ch < min_h:
        s = min_h / float(ch)
        crop_in = cv2.resize(crop, (max(1, int(cw * s)), min_h), interpolation=cv2.INTER_CUBIC)
    with _IMG_LOCK:
        people = _detect(_get_img_landmarker(kind), crop_in)
    out = []
    for p in people:
        q = p.copy()
        q[:, 0] = (x0 + p[:, 0] * cw) / W
        q[:, 1] = (y0 + p[:, 1] * ch) / H
        out.append(q)
    return out


def default_target_index(people):
    """プレビューの初期ターゲット = 最も大きく映っている人。"""
    if not people:
        return None
    return int(np.argmax([person_height(p) for p in people]))


def pick_nearest(people, point):
    if not people or point is None:
        return None
    d = [math.hypot(person_center(p)[0] - point[0], person_center(p)[1] - point[1]) for p in people]
    return int(np.argmin(d))


def match_center(people, center, max_d=0.2):
    """記録済みのターゲット中心に最も近い人の index（遠ければ None）。"""
    if not people or center is None:
        return None
    d = [math.hypot(person_center(p)[0] - center[0], person_center(p)[1] - center[1]) for p in people]
    i = int(np.argmin(d))
    return i if d[i] <= max_d else None


def find_first_person_frame(path, start=0, step=3, max_seconds=20, max_width=480, kind="full"):
    """動画の先頭から走査し、最初に人がはっきり映るフレーム番号を返す。"""
    import cv2

    info = get_video_info(path)
    limit = min(info["frames"], start + int(info["fps"] * max_seconds))
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    idx = start
    found = None
    while idx < limit:
        ok, img = cap.read()
        if not ok:
            break
        img = resize_frame(img, max_width)
        for p in detect_people_image(img, kind):
            if person_height(p) >= 0.15 and person_quality(p) >= 0.5:
                found = idx
                break
        if found is not None:
            break
        for _ in range(step - 1):
            cap.grab()
        idx += step
    cap.release()
    return found


# ----------------------------------------------------------------------
# 服装(見た目)による本人照合
# ----------------------------------------------------------------------
_HSV_BINS = [6, 3, 4]  # 色相6 x 彩度3 x 明度4 (白シャツと黒シャツを明度で区別するため明度も使う)


def _region_hist(hsv, x0, y0, x1, y1, core=0.55):
    """領域の横方向は中央 core 割だけを使う (隣の走者や背景の色が混ざるのを防ぐ)。"""
    import cv2

    H, W = hsv.shape[:2]
    cx, half = (x0 + x1) / 2.0, (x1 - x0) / 2.0 * core
    x0, x1 = cx - half, cx + half
    x0, x1 = max(0, int(x0)), min(W, int(math.ceil(x1)))
    y0, y1 = max(0, int(y0)), min(H, int(y1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    h = cv2.calcHist([hsv[y0:y1, x0:x1]], [0, 1, 2], None, _HSV_BINS,
                     [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    s = float(h.sum())
    return h / s if s > 0 else None


def appearance_signature(hsv, lms):
    """上半身(肩〜腰)と太もも(腰〜膝)の色ヒストグラム。取れない部位は含めない。"""
    H, W = hsv.shape[:2]
    sig = {}
    if all(lms[i, 3] >= 0.3 for i in (11, 12, 23, 24)):
        sh_y = float(lms[[11, 12], 1].mean()) * H
        hp_y = float(lms[[23, 24], 1].mean()) * H
        th = hp_y - sh_y
        if th > 6:
            xs = lms[[11, 12, 23, 24], 0] * W
            pad = 0.15 * th
            sig["torso"] = _region_hist(hsv, xs.min() - pad, sh_y + 0.1 * th, xs.max() + pad, hp_y - 0.05 * th)
    if all(lms[i, 3] >= 0.3 for i in (23, 24, 25, 26)):
        hp_y = float(lms[[23, 24], 1].mean()) * H
        kn_y = float(lms[[25, 26], 1].mean()) * H
        tl = kn_y - hp_y
        if tl > 6:
            xs = lms[[23, 24, 25, 26], 0] * W
            sig["thigh"] = _region_hist(hsv, xs.min() - 0.1 * tl, hp_y + 0.1 * tl, xs.max() + 0.1 * tl, kn_y - 0.1 * tl)
    sig = {k: v for k, v in sig.items() if v is not None}
    return sig or None


def appearance_distance(a, b):
    """0(同じ) 〜 1(全く違う)。比較できる部位が無ければ None。"""
    import cv2

    if not a or not b:
        return None
    ds = [float(cv2.compareHist(a[k], b[k], cv2.HISTCMP_BHATTACHARYYA)) for k in ("torso", "thigh")
          if k in a and k in b]
    return float(np.mean(ds)) if ds else None


def _blend_sig(old, new, alpha=0.15):
    if not old:
        return new
    if not new:
        return old
    out = dict(old)
    for k, v in new.items():
        if k in out:
            m = (1 - alpha) * out[k] + alpha * v
            out[k] = m / float(m.sum())
        else:
            out[k] = v
    return out


# ----------------------------------------------------------------------
# 描画
# ----------------------------------------------------------------------
def _draw_ground(img, ground_y, tol, alpha=0.2):
    import cv2

    h, w = img.shape[:2]
    y_line = min(h - 1, int(ground_y * h))
    y_top = min(h - 1, max(0, int((ground_y - tol) * h)))
    roi = img[y_top:, :]
    green = np.zeros_like(roi)
    green[:] = (0, 200, 0)
    cv2.addWeighted(green, alpha, roi, 1 - alpha, 0, roi)
    cv2.line(img, (0, y_line), (w, y_line), (0, 255, 0), 2)
    cv2.line(img, (0, y_top), (w, y_top), (0, 200, 0), 1)
    cv2.putText(img, "GROUND ZONE", (6, min(h - 6, y_top + 16)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)


def _draw_person(img, lms, color, thick):
    import cv2

    h, w = img.shape[:2]
    for a, b in POSE_CONNECTIONS:
        if lms[a, 3] > 0.3 and lms[b, 3] > 0.3:
            cv2.line(img, (int(lms[a, 0] * w), int(lms[a, 1] * h)),
                     (int(lms[b, 0] * w), int(lms[b, 1] * h)), color, thick, cv2.LINE_AA)
    for i in range(11, 33):
        if lms[i, 3] > 0.3:
            cv2.circle(img, (int(lms[i, 0] * w), int(lms[i, 1] * h)), thick + 1, color, -1, cv2.LINE_AA)


def _draw_ankles(img, lms, ground_y, tol):
    import cv2

    h, w = img.shape[:2]
    for i in (27, 28):
        if lms[i, 3] < 0.2:
            continue
        c = (int(lms[i, 0] * w), int(lms[i, 1] * h))
        in_zone = ground_y is not None and lms[i, 1] > ground_y - tol
        if in_zone:
            cv2.circle(img, c, 9, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, c, 9, (0, 255, 255), 2, cv2.LINE_AA)


def _label(img, text, org, color):
    import cv2

    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


TARGET_COLOR = (0, 140, 255)  # BGR: オレンジ
OTHER_COLOR = (170, 170, 170)


def render_preview(frame_bgr, people, target_idx, ground_y, tol, frame_idx, in_range, banner="", roles=True):
    """プレビュー画像(RGB)を返す。ターゲット/他の人/足首/接地ゾーン/範囲内外を描画。"""
    import cv2

    img = frame_bgr.copy()
    h, w = img.shape[:2]
    if ground_y is not None:  # None = 地面は自動検出（プレビューには描かない）
        _draw_ground(img, ground_y, tol)
    for i, p in enumerate(people):
        is_t = (i == target_idx)
        _draw_person(img, p, TARGET_COLOR if is_t else OTHER_COLOR, 3 if is_t else 1)
        head = (int(p[0, 0] * w) if p[0, 3] > 0.3 else int(person_center(p)[0] * w),
                max(14, int((p[0, 1] if p[0, 3] > 0.3 else person_center(p)[1] - 0.1) * h) - 18))
        if is_t:
            txt = f"#{i + 1} TARGET"
        elif roles:
            txt = f"#{i + 1} IGNORE"
        else:
            txt = f"#{i + 1}"
        _label(img, txt, head, TARGET_COLOR if is_t else (220, 220, 220))
        if is_t:
            _draw_ankles(img, p, ground_y, tol)
    border = (0, 200, 0) if (in_range or in_range is None) else (0, 0, 255)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), border, 6)
    if in_range is None:  # 開始フレームだけを見せるプレビュー
        state_txt = "START FRAME"
    else:
        state_txt = "IN RANGE" if in_range else "OUT OF RANGE"
    _label(img, f"Frame {frame_idx}  {state_txt}  {banner}".rstrip(), (10, 24), border)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _make_thumb(img, lms, size=110):
    """ロック中の人の切り抜き(確認用)。JPEGバイト列を返す。"""
    import cv2

    H, W = img.shape[:2]
    ok = lms[:, 3] > 0.3
    if ok.sum() < 4:
        return None
    x0, x1 = lms[ok, 0].min() * W, lms[ok, 0].max() * W
    y0, y1 = lms[ok, 1].min() * H, lms[ok, 1].max() * H
    px, py = 0.25 * (x1 - x0) + 10, 0.12 * (y1 - y0) + 6
    x0, x1 = max(0, int(x0 - px)), min(W, int(x1 + px))
    y0, y1 = max(0, int(y0 - py)), min(H, int(y1 + py))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = img[y0:y1, x0:x1]
    scale = size / float(crop.shape[0])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), size), interpolation=cv2.INTER_AREA)
    ok_j, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes() if ok_j else None


# ----------------------------------------------------------------------
# ターゲット追跡 (最初の走者1人だけをロックオン)
# ----------------------------------------------------------------------
class TargetTracker:
    """最初の走者「だけ」をロックオンし、それ以外の人物は一切追わない。

    - acquire(): ロック前。プレビューで指定した人(target_point)に近い人だけにロックする。
      指定が無ければ最初に映った人。別の人への自動切り替えはしない。
    - roi(): 前フレームの骨格の周辺(切り出し範囲)を返す。ここだけを検出する。
    - match(): 候補の中から「位置・体の大きさ・服の色」がロック中の人と合う1人だけを選ぶ。
    - hit()/miss(): 状態の更新。見失いが続く/画面端で消えたら ended=True。二度と再取得しない。
    """

    def __init__(self, target_point=None, fps=30.0, strictness="標準"):
        cfg = STRICTNESS.get(strictness, STRICTNESS["標準"])
        self.target_point = target_point
        self.fps = fps
        self.app_thr = cfg["app_thr"]
        self.lost_limit = max(4, int(fps * cfg["lost_sec"]))
        self.edge_lost_limit = max(2, int(fps * 0.1))
        self.max_wait = max(10, int(fps * 1.0))
        self.locked = False
        self.ended = False
        self.end_reason = ""
        self.center = None
        self.height = None
        self.vel = (0.0, 0.0)
        self.lost = 0
        self.wait = 0
        self.sig = None    # 追従して少しずつ更新する見た目
        self.sig0 = None   # ロック時の見た目 (基準。更新しない)
        self.lms = None
        self._blocked = False  # 直近の見失いが「近くの別の人に隠れた/別人しかいない」状態か

    def _end(self, reason):
        self.ended = True
        self.end_reason = reason

    # ---------- ロック前 ----------
    def _lock(self, p, hsv):
        self.locked = True
        self.center = person_center(p)
        h = person_height(p)
        self.height = h if h > 0 else None
        self.vel = (0.0, 0.0)
        self.lost = 0
        self.lms = p
        self.sig = appearance_signature(hsv, p) if hsv is not None else None
        self.sig0 = self.sig

    def acquire(self, people, hsv):
        """ロックできたらその人の index、まだなら None。"""
        self.wait += 1
        cands = [i for i, p in enumerate(people) if person_quality(p) >= 0.4]
        if self.target_point is not None:
            if cands:
                ds = {i: math.hypot(person_center(people[i])[0] - self.target_point[0],
                                    person_center(people[i])[1] - self.target_point[1]) for i in cands}
                i = min(ds, key=ds.get)
                if ds[i] < 0.25:
                    self._lock(people[i], hsv)
                    return i
            if self.wait > self.max_wait:
                self._end("指定したターゲットを開始位置で検出できなかったため解析を終了しました")
            return None
        if cands:  # 指定なし: 最初に映った人（同時に複数なら大きい人）
            big = [i for i in cands if person_height(people[i]) >= 0.12] or cands
            i = max(big, key=lambda j: person_height(people[j]))
            self._lock(people[i], hsv)
            return i
        return None

    # ---------- ロック後 ----------
    def roi(self, H, W):
        """前フレームの骨格の周辺の切り出し範囲 (x0, y0, x1, y1) ピクセル。"""
        p = self.lms
        ok = p[:, 3] > 0.3
        if ok.sum() < 4:
            return (0, 0, W, H)
        k = min(self.lost + 1, 4)
        xs, ys = p[ok, 0], p[ok, 1]
        cx = (xs.min() + xs.max()) / 2 + self.vel[0] * k
        cy = (ys.min() + ys.max()) / 2 + self.vel[1] * k
        bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
        grow = 1.0 + 0.25 * min(self.lost, 4)
        ph = max(bh * H * 1.5, 0.25 * H) * grow
        pw = max(bw * W * 1.6, ph * 0.9) * grow
        x0 = int(max(0, cx * W - pw / 2))
        x1 = int(min(W, cx * W + pw / 2))
        y0 = int(max(0, cy * H - ph / 2))
        y1 = int(min(H, cy * H + ph / 2))
        if x1 - x0 < 64 or y1 - y0 < 64:
            return (0, 0, W, H)
        return (x0, y0, x1, y1)

    def match(self, people, hsv):
        """ロック中の人と合う候補の index。合う人がいなければ None（状態は変更しない）。"""
        if not people or not self.locked or self.ended:
            return None
        k = min(self.lost + 1, 4)
        pred = (self.center[0] + self.vel[0] * k, self.center[1] + self.vel[1] * k)
        gate = min(0.12 + 0.02 * self.lost, 0.22)
        best, best_cost = None, 1e9
        self._blocked = False
        for i, p in enumerate(people):
            if person_quality(p) < 0.3:
                continue
            c = person_center(p)
            d = math.hypot(c[0] - pred[0], c[1] - pred[1])
            if d > gate:
                continue
            h = person_height(p)
            if self.height and h > 0 and not (0.65 <= h / self.height <= 1.55):
                self._blocked = True
                continue  # 体の大きさが違う = 別人
            sig = appearance_signature(hsv, p)
            ad = appearance_distance(self.sig, sig)
            ad0 = appearance_distance(self.sig0, sig)  # ロック時の基準とも照合 (見た目の混入によるドリフト防止)
            if (ad is not None and ad > self.app_thr) or (ad0 is not None and ad0 > min(1.0, self.app_thr + 0.15)):
                self._blocked = True
                continue  # 服の色が違う = 別人
            cost = d / gate + (1.5 * ad if ad is not None else 0.5)
            if cost < best_cost:
                best, best_cost = i, cost
        return best

    def hit(self, p, hsv, crowded=False):
        """採用した人で状態を更新。crowded=True (近くに別の人がいる) の間は見た目を更新しない。"""
        new = person_center(p)
        kk = self.lost + 1
        self.vel = (0.5 * self.vel[0] + 0.5 * (new[0] - self.center[0]) / kk,
                    0.5 * self.vel[1] + 0.5 * (new[1] - self.center[1]) / kk)
        self.center = new
        h = person_height(p)
        if h > 0:
            self.height = h if not self.height else 0.8 * self.height + 0.2 * h
        sig = appearance_signature(hsv, p)
        if self.sig0 is None and sig:
            self.sig0 = sig
        ad = appearance_distance(self.sig, sig)
        if sig and not crowded and (ad is None or ad < 0.35):  # 単独で、明らかに同じ人のときだけゆっくり更新
            self.sig = _blend_sig(self.sig, sig, alpha=0.08)
        self.lms = p
        self.lost = 0
        self._blocked = False

    def miss(self):
        self.lost += 1
        cx = self.center[0]
        exiting = (cx > 0.85 and self.vel[0] > 0.003) or (cx < 0.15 and self.vel[0] < -0.003)
        # 近くの別の人に隠れている間は少しだけ長く待つ (追い抜き・重なり対策)。ただし別人には乗り移らない
        limit = self.lost_limit * 2 if self._blocked else self.lost_limit
        if exiting and self.lost >= self.edge_lost_limit:
            self._end("ターゲットがフレームアウトしたため解析を終了しました")
        elif self.lost > limit:
            self._end("ターゲットを見失ったため（フレームアウトとみなし）解析を終了しました")


# ----------------------------------------------------------------------
# メイン解析
# ----------------------------------------------------------------------
def _reencode_h264(path):
    """ffmpeg があればブラウザ再生可能なH.264へ変換 (失敗したら元ファイルのまま)。"""
    if not shutil.which("ffmpeg"):
        return path, False
    out = path.replace(".mp4", "_h264.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        os.remove(path)
        return out, True
    except Exception:
        if os.path.exists(out):
            os.remove(out)
        return path, False


# ----------------------------------------------------------------------
# 接地区間の検出と「足首〜胸の線が地面に最も垂直になった瞬間」の選択
# ----------------------------------------------------------------------
# 各側の (肩, 腰, 膝, 足首, かかと, つま先) のランドマーク番号
_SIDE_IDX = {"Left": (11, 23, 25, 27, 29, 31), "Right": (12, 24, 26, 28, 30, 32)}


def _foot_point(lms, side):
    """足の最も低い点（足首・かかと・つま先のうち一番下）の (x, y)。見えなければ None。"""
    _, _, _, a, h, t = _SIDE_IDX[side]
    pts = [(float(lms[i, 0]), float(lms[i, 1])) for i in (a, h, t) if lms[i, 3] >= 0.2]
    if not pts:
        return None
    return float(np.mean([p[0] for p in pts])), max(p[1] for p in pts)


def _lower_foot(lms):
    """低い方の足 (side, x, y)。自動の地面検出で使う。"""
    fl, fr = _foot_point(lms, "Left"), _foot_point(lms, "Right")
    if fl is None and fr is None:
        return None
    if fr is None or (fl is not None and fl[1] >= fr[1]):
        return "Left", fl[0], fl[1]
    return "Right", fr[0], fr[1]


def _lower_ankle(lms):
    """低い方の足首 (side, x, y)。手動の地面（緑のライン）で使う。"""
    c = [(s, float(lms[i, 0]), float(lms[i, 1])) for s, i in (("Left", 27), ("Right", 28)) if lms[i, 3] >= 0.2]
    return max(c, key=lambda t: t[2]) if c else None


def joint_angles(lms, side, aspect):
    """膝角度・体幹角度・信頼度・曲がり具合(一直線からのずれ)を返す。
    座標は画面の縦横比を戻してから計算する（横長動画で角度がゆがまないように）。"""
    s, h, k, a = _SIDE_IDX[side][:4]
    S, Hp, K, A = ((float(lms[i, 0]) * aspect, float(lms[i, 1])) for i in (s, h, k, a))
    knee = calculate_angle(Hp, K, A)
    hip = calculate_angle(S, Hp, K)
    vis = float(min(lms[i, 3] for i in (s, h, k, a)))
    # 一直線からのずれ: 腰と膝が「肩と足首を結ぶ線」からどれだけ離れているか（体の長さで割る。0 = 完全に一直線）
    sx, sy = A[0] - S[0], A[1] - S[1]
    length = math.hypot(sx, sy) or 1e-6

    def dist(P):
        return abs(sx * (P[1] - S[1]) - sy * (P[0] - S[0])) / length

    return knee, hip, vis, (dist(Hp) + dist(K)) / length


def detect_stances(rec, fps, ground_y=None, tol=0.05, final=False):
    """ターゲットが接地している区間（着地〜離地）を検出する。
    rec = [(frame idx, landmarks)]。ground_y=None なら地面を足の最も低い点の動きから自動で推定する。"""
    n = len(rec)
    if n == 0:
        return []
    if ground_y is None:
        feet = [_lower_foot(l) for _, l in rec]
        ys = np.array([f[2] if f else np.nan for f in feet], dtype=float)
        half = max(3, int(round(fps * 0.3)))  # 前後0.3秒（必ず1回以上の接地を含む長さ）
        grounded = []
        for i in range(n):
            w = ys[max(0, i - half): i + half + 1]
            w = w[~np.isnan(w)]
            if feet[i] is None or len(w) < 3:
                grounded.append(False)
                continue
            ground = float(np.percentile(w, 85))  # その時間帯の「足の一番低い位置」= 地面
            margin = max(0.012, 0.06 * (person_height(rec[i][1]) or 0.3))  # 身長の約6%
            grounded.append(feet[i][2] >= ground - margin)
        safe = n - 1 - (0 if final else half)
    else:
        feet = [_lower_ankle(l) for _, l in rec]
        grounded = [f is not None and f[2] > ground_y - tol for f in feet]
        safe = n - 1

    segs, cur = [], None
    for i in range(n):
        if not grounded[i]:
            continue
        side, x, _ = feet[i]
        idx = rec[i][0]
        h = person_height(rec[i][1]) or 0.3
        # 1フレームの取りこぼしは同じ接地とみなす。足の位置が大きく前に移ったら次の一歩
        if cur is not None and idx - rec[cur["pos"][-1]][0] <= 2 and abs(x - cur["x"]) < 0.25 * h:
            cur["pos"].append(i)
            cur["sides"].append(side)
            cur["x"] = x
        else:
            cur = {"pos": [i], "sides": [side], "x": x}
            segs.append(cur)
    for sg in segs:
        sg["complete"] = final or sg["pos"][-1] + 2 <= safe
    return segs


def chest_point(lms, aspect):
    """胸の位置（両肩の中点から腰の中点へ 1/4 下がった点）。縦横比を戻した座標で返す。"""
    sh = lms[[11, 12], :2].mean(axis=0)
    hp = lms[[23, 24], :2].mean(axis=0)
    c = sh + 0.25 * (hp - sh)
    return float(c[0]) * aspect, float(c[1])


def lean_from_vertical(lms, side, aspect, ground_angle=0.0):
    """足首→胸の線が、地面に垂直な方向から何度傾いているか（符号付き・度）。0° = 地面に垂直。
    ground_angle は画面上での地面の傾き（ラジアン。右下がりが正）。"""
    a = _SIDE_IDX[side][3]
    ax, ay = float(lms[a, 0]) * aspect, float(lms[a, 1])
    cx, cy = chest_point(lms, aspect)
    vx, vy = cx - ax, cy - ay
    gx, gy = math.cos(ground_angle), math.sin(ground_angle)   # 地面の向き
    nx, ny = gy, -gx                                          # 地面に垂直・上向き
    return math.degrees(math.atan2(vx * gx + vy * gy, vx * nx + vy * ny))


def estimate_ground_angle(segs, rec, aspect):
    """各接地の足の最も低い点を結んで、画面上の地面の傾きを推定する（±10° まで。推定できなければ 0）。"""
    pts = []
    for sg in segs:
        fp = [_foot_point(rec[i][1], s) for i, s in zip(sg["pos"], sg["sides"])]
        fp = [p for p in fp if p is not None]
        if fp:
            pts.append((float(np.median([p[0] for p in fp])) * aspect, float(np.median([p[1] for p in fp]))))
    if len(pts) < 2:
        return 0.0
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if xs.max() - xs.min() < 0.3:   # 横方向に十分離れていないと傾きは決められない
        return 0.0
    slope = float(np.polyfit(xs, ys, 1)[0])
    return max(-math.radians(10), min(math.radians(10), math.atan(slope)))


def _pick_vertical_frame(cands):
    """cands = [(位置, 傾き°)]（接地中の時間順）。傾きの変化に直線を当てはめ、0°（垂直）を通る時点に
    最も近いフレームを選ぶ。1フレームずつの骨格のぶれに左右されにくい。"""
    if len(cands) <= 2:
        return min(cands, key=lambda c: abs(c[1]))[0]
    t = np.array([c[0] for c in cands], dtype=float)
    v = np.array([c[1] for c in cands], dtype=float)
    keep = np.ones(len(t), bool)
    for _ in range(2):   # 外れ値（大きく外れたフレーム）を除いて当てはめ直す
        k, b = np.polyfit(t[keep], v[keep], 1)
        res = np.abs(v - (k * t + b))
        mad = float(np.median(res[keep])) or 1e-6
        new_keep = res <= max(3.0 * mad, 2.0)
        if new_keep.sum() < 2 or (new_keep == keep).all():
            break
        keep = new_keep
    if abs(k) < 1e-6:
        target = t[keep][np.argmin(np.abs(v[keep]))]
    else:
        target = min(max(-b / k, t.min()), t.max())   # 垂直を通る時点（接地区間の外なら端）
    return int(cands[int(np.argmin(np.abs(t - target)))][0])


def shank_angle(lms, side, aspect, direction=1):
    """すね（足首→膝の線）と地面（画面の下辺と平行な線）の角度。進行方向側から測る（0〜180°、垂直 = 90°）。
    膝が足首より前（すねが前へ倒れる）なら 90° より小さく、足首が膝より前なら 90° より大きい。"""
    _, _, k, a = _SIDE_IDX[side][:4]
    vx = (float(lms[k, 0]) - float(lms[a, 0])) * aspect * direction
    vy = float(lms[a, 1]) - float(lms[k, 1])   # 上向きを正に
    return int(round(math.degrees(math.atan2(vy, vx))))


def running_direction(rec):
    """走る向き（画面右へ = 1、左へ = -1）。"""
    if len(rec) < 2:
        return 1
    return 1 if person_center(rec[-1][1])[0] >= person_center(rec[0][1])[0] else -1


def _build_steps(segs, rec, aspect, ground_angle=0.0):
    """接地区間ごとに、足首〜胸の線が地面（画面の下辺と平行）に最も垂直になったフレームを選び、
    すねの角度（対地面）と体幹（股関節）の角度を評価する。"""
    direction = running_direction(rec)
    steps, skipped = [], []
    for sg in segs:
        if not sg["complete"]:
            continue
        if sg["pos"][0] == 0:
            continue  # 追跡を始めた時点ですでに接地中（着地の瞬間が見えていない）の接地は数えない
        cands, info = [], {}
        for j, (i, side) in enumerate(zip(sg["pos"], sg["sides"])):
            idx, lms = rec[i]
            knee, hip, vis, bend = joint_angles(lms, side, aspect)
            # 明らかな誤検出（極端な角度・低信頼）だけ除外
            if vis >= 0.3 and 90 <= knee <= 180 and 110 <= hip <= 180:
                lean = lean_from_vertical(lms, side, aspect, ground_angle)
                cands.append((idx, lean))
                info[idx] = (side, knee, hip, bend, lean)
        td, to = rec[sg["pos"][0]][0], rec[sg["pos"][-1]][0]
        if not cands:
            skipped.append(td)
            continue
        idx = _pick_vertical_frame(cands)
        side, knee, hip, bend, lean = info[idx]
        shank = shank_angle(dict(rec)[idx], side, aspect, direction)
        s_eval, s_res, s_drill = evaluate_shank(shank)
        h_eval, h_res, h_drill = evaluate_hip(hip)
        steps.append({
            "step": len(steps) + 1, "frame": idx, "touchdown": td, "toeoff": to, "leg": side,
            "shank_ang": shank, "shank_eval": s_eval, "shank_res": s_res, "shank_drill": s_drill,
            "shank_ideal": shank_ideal_text(),
            "hip_ang": hip, "hip_eval": h_eval, "hip_res": h_res, "hip_drill": h_drill,
            "knee_joint": knee,  # 参考：膝の関節角（腰-膝-足首）
            "lean": round(abs(float(lean)), 1), "bend": round(float(bend), 4),
        })
    return steps, skipped


def analyze_sprint(input_video_path, ground_y_normalized=0.8, start_frame=0, end_frame=None,
                   target_point=None, ground_tol=0.05, max_width=640, dry_run=False,
                   progress_callback=None, max_captures=40, strictness="標準", max_steps=3, model="full",
                   write_video=True, max_frames=1500):
    """
    戻り値: (output_video_path or None, report_text, extras)
      extras = {captures, thumbs, trajectory, track, lock_start, lock_end, end_reason, codec, playable, size,
                contacts, steps}
    ground_y_normalized=None のときは、地面を走者の足の動きから自動で検出する（推奨）。
    数値のときは、その高さ（±ground_tol）を地面として使う（手動指定）。
    各接地区間（着地〜離地）の中で、足首〜胸の線が地面に最も垂直になった瞬間の角度を計測する。
    dry_run=True の場合は動画・静止画を出力せず、追跡と接地検出のみ行う。
    write_video=False の場合は解析動画だけを書き出さない（接地のキャプチャは作る）。
    """
    import cv2

    auto_ground = ground_y_normalized is None
    gy, tol = (None, ground_tol) if auto_ground else (float(ground_y_normalized), float(ground_tol))

    info = get_video_info(input_video_path)
    fps = info["fps"]
    total = info["frames"]
    start_frame = max(0, int(start_frame))
    end_frame = total - 1 if end_frame is None else min(int(end_frame), total - 1)
    if end_frame < start_frame:
        raise ValueError("解析範囲の終了フレームが開始フレームより前になっています。")

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError("動画を開けませんでした。")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    landmarker = _make_landmarker(video_mode=True, num_poses=4, kind=model)  # ロック前・再取得用(画面全体)
    tracker = TargetTracker(target_point, fps, strictness)

    writer = None
    out_path = None
    codec_used = None
    size = None
    captures = []
    thumbs = []
    trajectory = []
    track = {}
    rec = []          # [(frame idx, landmarks)] ターゲットが取れたフレームだけ
    frames_jpg = {}   # frame idx -> 描画前の縮小フレーム(JPEG)。計測フレームのキャプチャ作成用
    aspect = 16 / 9.0

    lock_start = None
    lock_end = None
    end_reason = "指定した終了フレームまで解析しました"
    last_ts = -1
    n_done = 0
    n_matched = 0
    thumb_step = max(1, int(fps * 0.2))
    check_every = max(1, int(round(fps / 30.0)))
    n_all = end_frame - start_frame + 1

    try:
        idx = start_frame
        while idx <= end_frame:
            ok, raw = cap.read()
            if not ok:
                end_reason = "動画の終端に到達しました"
                break
            img = resize_frame(raw, max_width)  # 表示・描画・全体検出用 (縮小)。切り出し検出は元解像度の raw から行う
            H, W = img.shape[:2]
            aspect = W / float(H)

            ts = max(int(n_done * 1000 / fps), last_ts + 1)
            last_ts = ts

            lms = None  # このフレームのターゲットの骨格 (見つからなければ None)
            if not tracker.locked:
                people = _detect(landmarker, img, ts)
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if people else None
                ti = tracker.acquire(people, hsv)
                if ti is not None:
                    lms = people[ti]
            else:
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                # ① 前フレームの骨格の周辺だけを検出 (ROI追跡)
                x0, y0, x1, y1 = tracker.roi(H, W)
                sx, sy = raw.shape[1] / float(W), raw.shape[0] / float(H)
                people = detect_people_roi(
                    raw, (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)), kind=model)
                ti = tracker.match(people, hsv)
                # ② 取れなければ画面全体で探し直す (同じ人かどうかは位置・大きさ・服の色で厳密に確認)
                if ti is None:
                    full = _detect(landmarker, img, ts)
                    j = tracker.match(full, hsv)
                    if j is not None:
                        people, ti = full, j
                if ti is not None:
                    lms = people[ti]
                    cx0, cy0 = person_center(lms)
                    crowded = any(math.hypot(person_center(q)[0] - cx0, person_center(q)[1] - cy0) < 0.10
                                  for j, q in enumerate(people) if j != ti and person_quality(q) >= 0.3)
                    tracker.hit(lms, hsv, crowded)
                else:
                    tracker.miss()

            if tracker.ended:
                end_reason = tracker.end_reason
                if lock_end is not None:
                    end_reason += f"（最後に検出: フレーム {lock_end}）"
                break

            ankle_y_val = None
            if lms is not None:
                if lock_start is None:
                    lock_start = idx
                lock_end = idx
                track[idx] = person_center(lms)
                ankle_y_val = lowest_ankle_y(lms)
                if n_matched % thumb_step == 0 and len(thumbs) < 30:
                    tb = _make_thumb(img, lms)  # 描画前の画像から切り抜く
                    if tb is not None:
                        thumbs.append((idx, tb))
                n_matched += 1
                if not dry_run:
                    ok_j, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if ok_j:
                        frames_jpg[idx] = buf.tobytes()
                rec.append((idx, lms))
            trajectory.append((idx, ankle_y_val))

            if not dry_run and write_video:
                disp = img  # 縮小済みフレームをそのまま加工（JPEG保存の後なので保存画像には影響しない）
                if not auto_ground:
                    _draw_ground(disp, gy, tol)
                if lms is not None:  # ターゲット以外は描画もしない
                    _draw_person(disp, lms, TARGET_COLOR, 2)
                    _draw_ankles(disp, lms, gy, tol)
                    _label(disp, "TARGET", (10, 22), TARGET_COLOR)
                if writer is None:
                    size = (disp.shape[1], disp.shape[0])
                    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                    for cc in ("avc1", "mp4v"):
                        w_ = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*cc), fps, size)
                        if w_.isOpened():
                            writer, codec_used = w_, cc
                            break
                        w_.release()
                    if writer is None:
                        raise RuntimeError("動画書き出しを初期化できませんでした。")
                writer.write(disp)

            n_done += 1
            idx += 1

            # 最初のN歩分の接地区間（離地まで）が取れたら打ち切り
            if max_steps and rec and n_done % check_every == 0:
                got, _ = _build_steps(detect_stances(rec, fps, gy, tol, final=False), rec, aspect,
                                      None if auto_ground else 0.0)
                if len(got) >= max_steps:
                    end_reason = f"ロックした走者の最初の{max_steps}歩分の接地を取得したため解析を終了しました"
                    break
            if len(rec) >= max_frames:
                end_reason = "解析できる長さの上限に達したため解析を終了しました"
                break

            if n_done % 60 == 0:
                gc.collect()
            if progress_callback and n_done % 5 == 0:
                progress_callback(min(1.0, n_done / n_all), f"フレーム {idx}/{end_frame + 1} を処理中...")
    finally:
        cap.release()
        landmarker.close()
        if writer is not None:
            writer.release()
        gc.collect()

    # ---- 接地区間ごとに「足首〜胸の線が地面に最も垂直な瞬間」を選ぶ ----
    # 地面は常に「画面の下辺と平行な線」として扱う
    steps, skipped = _build_steps(detect_stances(rec, fps, gy, tol, final=True), rec, aspect, 0.0)
    if max_steps and len(steps) > max_steps:
        steps = steps[:max_steps]
    if max_steps and len(steps) >= max_steps:
        skipped = [f for f in skipped if f < steps[-1]["touchdown"]]

    # ---- 計測フレームのキャプチャ ----
    if not dry_run:
        rec_map = dict(rec)
        for s in steps[:max_captures]:
            jpg = frames_jpg.get(s["frame"])
            if jpg is None:
                continue
            im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            lms = rec_map[s["frame"]]
            h_, w_ = im.shape[:2]
            if not auto_ground:
                _draw_ground(im, gy, tol)
            an = _SIDE_IDX[s["leg"]][3]
            cx_, cy_ = chest_point(lms, 1.0)
            # 足首〜胸を結ぶ線（この線が地面に最も垂直になった瞬間を計測している）
            cv2.line(im, (int(lms[an, 0] * w_), int(lms[an, 1] * h_)), (int(cx_ * w_), int(cy_ * h_)),
                     (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(im, (int(cx_ * w_), int(cy_ * h_)), 4, (255, 255, 255), -1, cv2.LINE_AA)
            _draw_person(im, lms, TARGET_COLOR, 2)
            _draw_ankles(im, lms, gy, tol)
            _label(im, "TARGET", (10, 22), TARGET_COLOR)
            _label(im, f"STEP {s['step']} ({s['leg']})  shank {s['shank_ang']}  trunk {s['hip_ang']}",
                   (10, h_ - 12), (0, 255, 255))
            ok_j, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok_j:
                captures.append((s["step"], buf.tobytes(), f"第{s['step']}歩目 / Frame {s['frame']} / {s['leg']}脚"))
    frames_jpg.clear()

    playable = False
    if out_path is not None:
        if codec_used == "avc1":
            playable = True
        else:
            out_path, playable = _reencode_h264(out_path)

    # ------------------------------ レポート ------------------------------
    report_text = "### 🏃‍♂️ スプリント バイオメカニクス 診断レポート（エリート基準連動型）\n\n"
    report_text += "> 📌 **【ラルフ・マン エリート基準（比較用）】**\n"
    report_text += (f"> * **すねの角度（膝〜足首の線と地面の角度。垂直 = 90°）:** `{shank_ideal_text()}`"
                    f"{' が理想' if SHANK_IDEAL_RANGE else '（基準値が未設定のため評価なし）'}\n")
    report_text += "> * **体幹角度（股関節: 肩-腰-膝）:** `170〜176度` が理想\n\n"
    report_text += ("> 📐 **計測タイミング:** 各接地（着地〜離地）の中で、足首〜胸の線が地面に最も垂直になった瞬間\n"
                    "> * 地面の向きは、画面の下辺と平行な線として扱います\n"
                    f"> * 地面: {'走者の足の動きから自動検出' if auto_ground else f'手動指定（高さ {gy:.3f}・幅 {tol:.3f}）'}\n\n")
    if lock_start is not None:
        report_text += (f"> 🎯 **解析対象:** 最初にロックオンした走者 1名のみ（フレーム {lock_start}〜{lock_end}）\n"
                        f"> * {end_reason}\n"
                        f"> * それ以外の人物は追跡・解析の対象外です\n\n")
    else:
        report_text += f"> ⚠️ ターゲットをロックオンできませんでした。{end_reason}\n\n"
    report_text += "---\n\n"

    if len(steps) == 0:
        report_text += "⚠️ **エリート基準の評価対象となる安定した接地データが検出されませんでした。**\n"
        report_text += "\n解析を始める位置や、地面の設定（自動／手動）を見直して再実行してください。\n"
    else:
        for data in steps:
            report_text += (f"**【第 {data['step']} 歩目】（{data['leg']} 脚 / 接地 Frame {data['touchdown']}〜"
                            f"{data['toeoff']}、計測 Frame {data['frame']}・足首〜胸の傾き {data['lean']}度）**\n")
            report_text += (f"* **すねの角度（対地面）:** `計測値 {data['shank_ang']}度` （基準: {data['shank_ideal']}） "
                            f"-> **{data['shank_eval']}**\n")
            if data["shank_res"]:
                report_text += f"  * *原因:* {data['shank_res']}\n  * *対策:* {data['shank_drill']}\n"
            report_text += (f"* **体幹角度:** `計測値 {data['hip_ang']}度` （基準: 170〜176度） "
                            f"-> **{data['hip_eval']}**\n")
            if data["hip_res"]:
                report_text += f"  * *原因:* {data['hip_res']}\n  * *対策:* {data['hip_drill']}\n"
            report_text += "\n---\n"
    if skipped:
        report_text += (f"\n※ 低信頼・極端な角度のため計測できなかった接地: {len(skipped)}件 "
                        f"（接地開始 Frame {', '.join(map(str, skipped[:10]))}{' ...' if len(skipped) > 10 else ''}）\n")

    extras = {
        "captures": captures,
        "thumbs": thumbs,
        "trajectory": trajectory,
        "track": track,
        "lock_start": lock_start,
        "lock_end": lock_end,
        "end_reason": end_reason,
        "codec": codec_used,
        "playable": playable,
        "size": size,
        "contacts": [d["frame"] for d in steps],
        "touchdowns": [d["touchdown"] for d in steps],
        "steps": steps,  # 歩ごとの接地区間・計測フレーム・角度・評価・原因・ドリル（画面表示用）
        "auto_ground": auto_ground,
    }
    return out_path, report_text, extras
