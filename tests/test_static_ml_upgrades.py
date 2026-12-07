"""Unit tests for static ML upgrades: extended kinematics, CosFace margin, training, and temperature scaling."""

from __future__ import annotations

import csv
import hashlib

import numpy as np
import pytest
import torch

from ml.calibrate_f1 import calibrate, fit_temperature, load_calibration, load_calibration_params
from ml.data_io import CSV_COLUMNS
from ml.model import CosinePrototypeHead, SignMLP, TorchKinematicEnricher, load_checkpoint, save_checkpoint
from ml.predict import SignPredictor
from ml.preprocessing import (
    EXTENDED_KINEMATIC_NUM_FEATURES,
    PREPROCESSING_VERSION,
    STATIC_HAND_CANONICAL,
    augment_landmarks_3d,
    compute_kinematic_features,
    normalize_landmarks,
)
from ml.train import TrainConfig, train


def _random_hand(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = rng.normal(loc=0.5, scale=0.1, size=(21, 3)).astype(np.float32)
    return normalize_landmarks(pts)


def test_extended_kinematics_numpy_and_torch_match() -> None:
    norm63 = _random_hand(7)
    np_ext = compute_kinematic_features(norm63, extended=True)
    assert np_ext.shape == (EXTENDED_KINEMATIC_NUM_FEATURES,)
    assert np.all(np.isfinite(np_ext))

    enricher = TorchKinematicEnricher(extended=True)
    torch_ext = enricher(torch.from_numpy(norm63).unsqueeze(0)).squeeze(0).numpy()
    np.testing.assert_allclose(np_ext, torch_ext, atol=1e-5)

    # First 91 dims match standard kinematics
    np_base = compute_kinematic_features(norm63, extended=False)
    np.testing.assert_allclose(np_ext[:91], np_base, atol=1e-6)


def test_augment_landmarks_3d_anisotropic_and_zero_scale() -> None:
    norm63 = _random_hand(11)
    aug = augment_landmarks_3d(norm63, rng=np.random.default_rng(1))
    assert aug.shape == (63,)
    assert np.allclose(aug[:3], 0.0, atol=1e-6)
    assert np.isclose(np.linalg.norm(aug.reshape(21, 3), axis=1).max(), 1.0, atol=1e-4)

    # Zero augmentation parameters leave features unchanged
    unchanged = augment_landmarks_3d(
        norm63,
        rng=np.random.default_rng(1),
        max_z_deg=0.0,
        max_tilt_deg=0.0,
        jitter_std=0.0,
        xy_scale_jitter=0.0,
        z_scale_jitter=0.0,
    )
    np.testing.assert_allclose(unchanged, norm63, atol=1e-6)


def test_cosface_margin_penalizes_only_target_class() -> None:
    head = CosinePrototypeHead(16, 4, init_scale=10.0)
    emb = torch.randn(3, 16)
    targets = torch.tensor([0, 2, 1])

    plain = head(emb)
    margined = head(emb, targets=targets, margin=0.2)
    diff = plain - margined
    scale = float(head.log_scale.exp().clamp(1.0, 50.0).item())
    for row, cls in enumerate(targets.tolist()):
        for col in range(4):
            expected = scale * 0.2 if col == cls else 0.0
            assert np.isclose(float(diff[row, col]), expected, atol=1e-4)


def test_static_train_with_extended_kinematics_warmup_margin_and_early_stop(tmp_path) -> None:
    data = tmp_path / "static.csv"
    with data.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for i in range(18):
            label = "A" if i < 9 else "B"
            pts = np.random.default_rng(i).normal(loc=0.0 if label == "A" else 0.5, scale=0.05, size=(21, 3))
            writer.writerow([label, f"sess-{i}", "Right", PREPROCESSING_VERSION, *normalize_landmarks(pts)])

    output = tmp_path / "static_ext.pth"
    config = TrainConfig(
        epochs=6,
        hidden_sizes=(32, 16),
        extended_kinematics=True,
        cosine_margin=0.1,
        warmup_epochs=2,
        grad_clip_norm=1.0,
        early_stopping_patience=3,
        class_weighting="sqrt",
        device="auto",
    )
    result = train(str(data), str(output), config)
    assert result["best_epoch"] >= 1
    model, labels, _ = load_checkpoint(output)
    assert labels == ["A", "B"]
    assert model.extended_kinematics is True


def test_temperature_calibration_and_sign_predictor_integration(tmp_path) -> None:
    # Overconfident logits with one error -> optimal temperature should be > 1.0
    logits = np.array(
        [[10.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 10.0], [10.0, 0.0]],
        dtype=np.float32,
    )
    targets = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    temp = fit_temperature(logits, targets)
    assert temp > 1.5

    model_path = tmp_path / "model.pth"
    model = SignMLP(2, hidden_sizes=(8,), static_hand_preprocessing=STATIC_HAND_CANONICAL)
    save_checkpoint(model_path, model, ["A", "B"])

    cache = tmp_path / "val_preds.npz"
    np.savez(
        cache,
        logits=logits,
        targets=targets,
        labels=["A", "B"],
        split="validation",
        model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        dataset_sha256="abc",
    )
    cal_path = tmp_path / "calibration.json"
    cal = calibrate(cache, cal_path)
    assert cal["temperature"] > 1.5
    threshold, loaded_temp = load_calibration_params(cal_path, model_path, ["A", "B"])
    assert load_calibration(cal_path, model_path, ["A", "B"]) == threshold
    assert np.isclose(loaded_temp, cal["temperature"])

    predictor = SignPredictor(model_path, calibration_path=cal_path)
    assert np.isclose(predictor.temperature, loaded_temp)


def test_sign_predictor_ood_cosine_and_centroid_gates(tmp_path) -> None:
    model_path = tmp_path / "ood_model.pth"
    model = SignMLP(2, hidden_sizes=(8,), static_hand_preprocessing=STATIC_HAND_CANONICAL)
    pts_a = np.random.default_rng(1).normal(loc=0.5, scale=0.1, size=(21, 3)).astype(np.float32)
    norm_a = normalize_landmarks(pts_a)
    centroids = {"A": norm_a.tolist(), "B": (-norm_a).tolist()}
    save_checkpoint(model_path, model, ["A", "B"], class_centroids=centroids)

    # Without OOD gates (threshold=0) prediction is accepted
    open_pred = SignPredictor(model_path, confidence_threshold=0.0)
    base = open_pred.predict(pts_a, handedness="Right")
    assert base.label in ("A", "B")

    # Impossibly strict cosine gate rejects even when softmax passes
    strict_cos = SignPredictor(model_path, confidence_threshold=0.0, min_cosine_similarity=0.9999)
    res_cos = strict_cos.predict(pts_a, handedness="Right")
    assert res_cos.label is None and res_cos.raw_label == base.raw_label

    # Strict centroid distance gate rejects far landmarks while passing near-zero distance
    far_pts = np.random.default_rng(99).normal(loc=0.5, scale=0.1, size=(21, 3)).astype(np.float32)
    strict_dist = SignPredictor(model_path, confidence_threshold=0.0, max_centroid_distance=0.01)
    assert strict_dist.predict(far_pts, handedness="Right").label is None
