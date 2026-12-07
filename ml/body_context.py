"""Versioned two-hand shape + image-plane body context for dynamic signs.

Pose, face and hand depth have different origins; only x/y are compared across
trackers. Hand-local z is retained within each 63-feature hand block.
"""
from __future__ import annotations
import numpy as np
from ml.preprocessing import normalize_landmarks

BODY_CONTEXT_VERSION = "hands_upper_body_xy_v2"
BODY_NAMES = ("nose", "chin", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow")
TEMPLE_CONTEXT_VERSION = "hands_upper_body_temples_xy_v3"
TEMPLE_NUM_FEATURES = 180
BODY_FEATURE_WIDTHS = (150, TEMPLE_NUM_FEATURES)
DETECTED_BODY_NAMES = BODY_NAMES + ("temple A", "temple B")


def sequence_contract(width):
    from ml.preprocessing import SEQUENCE_PREPROCESSING_VERSION
    if width == TEMPLE_NUM_FEATURES:
        return TEMPLE_CONTEXT_VERSION
    return BODY_CONTEXT_VERSION if width == 150 else SEQUENCE_PREPROCESSING_VERSION


BODY_NUM_FEATURES = 150  # 126 hand-local XYZ + 8 (relative x, relative y, visibility)


def context_features(hands, body: np.ndarray | None, *, temple_context: bool = False) -> np.ndarray:
    """Return finite features, masking unavailable body points explicitly."""
    if temple_context:
        return temple_features(hands, body)
    out = np.zeros(BODY_NUM_FEATURES, dtype=np.float32)
    wrists = np.full((2, 2), np.nan, dtype=np.float32)
    for slot, label in enumerate(("Left", "Right")):
        hand = next((h for h in hands if h.handedness == label), None)
        if hand is not None:
            points = np.asarray(hand.to_numpy(), dtype=np.float32)
            if points.shape != (21, 3) or not np.isfinite(points).all():
                continue
            try:
                out[slot*63:(slot+1)*63] = normalize_landmarks(points)
                wrists[slot] = points[0, :2]
            except ValueError:
                continue
    if body is None:
        return out
    body = np.asarray(body, dtype=np.float32)
    if body.shape == (8, 2):
        body = body[:6]
    if body.shape != (6, 2):
        raise ValueError("Body context must contain six image-plane points (6, 2)")
    if not np.isfinite(body[2:4]).all():
        return out
    origin = body[2:4].mean(axis=0)
    scale = float(np.linalg.norm(body[2] - body[3]))
    if scale < 1e-5:
        return out
    points = np.concatenate((body, wrists))
    valid = np.isfinite(points).all(axis=1)
    context = out[126:].reshape(8, 3)
    context[valid, :2] = (points[valid] - origin) / scale
    context[valid, 2] = 1
    return out


def temple_features(hands, body):
    """Append temple-region positions and hand/head offsets; preserve v2 prefix.

    Face mesh vertices 127 and 356 are lateral-face temple-region proxies, not
    exact anatomical contact points. All cross-tracker geometry uses image x/y.
    Added layout: two shoulder-normalized anchor triples, then eight head-width
    normalized offset triples (Left/Right hand, anchor 127/356, wrist/index tip).
    """
    out = np.zeros(TEMPLE_NUM_FEATURES, dtype=np.float32)
    out[:150] = context_features(hands, body)
    if body is None:
        return out
    body = np.asarray(body, dtype=np.float32)
    if body.shape != (8, 2):
        raise ValueError("Temple mode requires eight detected reference points; re-record with temples enabled")
    shoulders, temples = body[2:4], body[6:8]
    if not np.isfinite(shoulders).all():
        return out
    shoulder_width = float(np.linalg.norm(shoulders[0] - shoulders[1]))
    if shoulder_width < 1e-5:
        return out
    anchors = out[150:156].reshape(2, 3)
    valid = np.isfinite(temples).all(axis=1)
    anchors[valid, :2] = (temples[valid] - shoulders.mean(axis=0)) / shoulder_width
    anchors[valid, 2] = 1
    if not valid.all():
        return out
    head_width = float(np.linalg.norm(temples[0] - temples[1]))
    if head_width < 1e-5:
        anchors[:] = 0
        return out
    offsets = out[156:].reshape(2, 2, 2, 3)
    for slot, label in enumerate(("Left", "Right")):
        hand = next((h for h in hands if h.handedness == label), None)
        if hand is None or not np.any(out[slot*63:(slot+1)*63]):
            continue
        points = np.asarray(hand.to_numpy(), dtype=np.float32)[[0,8], :2]
        offsets[slot, :, :, :2] = (points[None, :, :] - temples[:, None, :]) / head_width
        offsets[slot, :, :, 2] = 1
    return out


def resample_context(features, target_length):
    # Visibility stays binary; interpolate coordinates only when both endpoints
    # are visible, so tracking loss never becomes a fabricated point.
    features = np.asarray(features, dtype=np.float32)
    positions = np.linspace(0, len(features)-1, target_length)
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    alpha = (positions-lo)[:, None]
    out = (features[lo]*(1-alpha) + features[hi]*alpha).astype(np.float32)
    src = features[:, 126:].reshape(len(features), -1, 3)
    dst = out[:, 126:].reshape(target_length, -1, 3)
    valid = (src[lo, :, 2] == 1) & (src[hi, :, 2] == 1)
    dst[:, :, 2] = valid
    dst[:, :, :2] *= valid[:, :, None]
    for slot in range(2):
        valid_hand = np.any(features[lo, slot*63:(slot+1)*63], axis=1) & np.any(features[hi, slot*63:(slot+1)*63], axis=1)
        out[:, slot*63:(slot+1)*63] *= valid_hand[:, None]
    return out


def mirror_body_sequence(sequence: np.ndarray) -> np.ndarray:
    """Horizontally mirror a 150- or 180-feature body-context sequence (Left <-> Right)."""
    arr = np.asarray(sequence, dtype=np.float32)
    single_1d = arr.ndim == 1
    if single_1d:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] not in BODY_FEATURE_WIDTHS:
        raise ValueError(f"Expected body-context width in {BODY_FEATURE_WIDTHS}, got {arr.shape}")

    steps, width = arr.shape
    out = arr.copy()

    # 1. Swap Left (0:63) <-> Right (63:126) hand slots and negate hand-local x
    left = arr[:, :63].copy()
    right = arr[:, 63:126].copy()
    left[:, 0::3] *= -1.0
    right[:, 0::3] *= -1.0
    out[:, :63] = right
    out[:, 63:126] = left

    # 2. Upper-body anchors (126:150): [nose, chin, L_sh, R_sh, L_el, R_el, L_wr, R_wr]
    ctx = arr[:, 126:150].reshape(steps, 8, 3).copy()
    ctx = ctx[:, [0, 1, 3, 2, 5, 4, 7, 6], :]
    ctx[:, :, 0] *= -1.0
    out[:, 126:150] = ctx.reshape(steps, 24)

    # 3. Temple anchors (150:156) and hand-to-temple offsets (156:180)
    if width == TEMPLE_NUM_FEATURES:
        anchors = arr[:, 150:156].reshape(steps, 2, 3).copy()
        anchors = anchors[:, [1, 0], :]
        anchors[:, :, 0] *= -1.0
        out[:, 150:156] = anchors.reshape(steps, 6)

        offsets = arr[:, 156:180].reshape(steps, 2, 2, 2, 3).copy()
        # Swap hand slot (axis 1: Left <-> Right) and temple anchor (axis 2: 127 <-> 356)
        offsets = offsets[:, ::-1, ::-1, :, :]
        offsets[:, :, :, :, 0] *= -1.0
        out[:, 156:180] = offsets.reshape(steps, 24)

    out[out == 0] = 0.0
    return out[0] if single_1d else out


def augment_body_sequence(
    sequence: np.ndarray,
    rng: np.random.Generator | None = None,
    *,
    max_z_deg: float = 10.0,
    max_tilt_deg: float = 6.0,
    hand_jitter_std: float = 0.003,
    body_jitter_std: float = 0.004,
    body_scale_jitter: float = 0.06,
    body_shift_jitter: float = 0.025,
    max_trim_ratio: float = 0.10,
    mirror_prob: float = 0.5,
) -> np.ndarray:
    """Safely augment 150/180-feature body-context sequences without corrupting visibility masks."""
    rng = rng or np.random.default_rng()
    out = np.asarray(sequence, dtype=np.float32).copy()
    if out.ndim != 2 or out.shape[1] not in BODY_FEATURE_WIDTHS:
        raise ValueError(f"Expected body-context sequence width in {BODY_FEATURE_WIDTHS}, got {out.shape}")

    if mirror_prob > 0 and rng.random() < mirror_prob:
        out = mirror_body_sequence(out)

    steps, width = out.shape

    # 1. Clip-wide 3D rotation + jitter on each visible wrist-local 63-dim hand block
    rx = np.deg2rad(rng.uniform(-max_tilt_deg, max_tilt_deg))
    ry = np.deg2rad(rng.uniform(-max_tilt_deg, max_tilt_deg))
    rz = np.deg2rad(rng.uniform(-max_z_deg, max_z_deg))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    rot = rot_z @ rot_y @ rot_x

    hands = out[:, :126].reshape(steps, 2, 21, 3)
    valid_hands = np.any(np.abs(hands) > 1e-7, axis=(2, 3))
    rotated = hands @ rot.T
    if hand_jitter_std > 0:
        noise = rng.normal(0.0, hand_jitter_std, size=rotated.shape).astype(np.float32)
        noise[:, :, 0, :] = 0.0  # Keep hand-local wrist anchored at origin
        rotated = rotated + noise
    hands = np.where(valid_hands[:, :, None, None], rotated, 0.0)
    out[:, :126] = hands.reshape(steps, 126)

    # 2. Body/temple image-plane context: keep visibility flags strictly binary
    ctx = out[:, 126:].reshape(steps, -1, 3)
    vis = ctx[:, :, 2] > 0.5
    scale = float(rng.uniform(1.0 - body_scale_jitter, 1.0 + body_scale_jitter))
    ctx[:, :, :2] *= scale
    # Anchor triples (first 8 for v2, first 10 for v3) can shift slightly; offsets (156:180) are relative
    anchor_count = 10 if width == TEMPLE_NUM_FEATURES else 8
    shift = rng.uniform(-body_shift_jitter, body_shift_jitter, size=(1, 1, 2)).astype(np.float32)
    ctx[:, :anchor_count, :2] += shift
    if body_jitter_std > 0:
        ctx[:, :, :2] += rng.normal(0.0, body_jitter_std, size=ctx[:, :, :2].shape).astype(np.float32)
    ctx[:, :, 2] = vis.astype(np.float32)
    ctx[:, :, :2] *= vis[:, :, None]
    out[:, 126:] = ctx.reshape(steps, width - 126)

    # 3. Mild temporal crop/phase jitter via visibility-safe resampling
    if steps >= 10 and max_trim_ratio > 0 and rng.random() < 0.5:
        max_trim = max(1, int(steps * max_trim_ratio))
        start = int(rng.integers(0, max_trim + 1))
        end = steps - int(rng.integers(0, max_trim + 1))
        if end - start >= max(6, steps // 2):
            out = resample_context(out[start:end], steps)

    return out.astype(np.float32)
