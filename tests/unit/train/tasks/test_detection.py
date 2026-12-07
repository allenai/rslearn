import shapely
import torch

from rslearn.const import WGS84_PROJECTION
from rslearn.train.model_context import SampleMetadata
from rslearn.train.tasks.detection import DetectionTask, F1Metric
from rslearn.utils.feature import Feature
from rslearn.utils.geometry import STGeometry

EPSILON = 1e-4


def test_f1_metric() -> None:
    # Try 1 tp, 1 fp, 2 fn at best score threshold (0.4 F1).
    # (At 0.5 it should be 2 fp but at 0.9 it is 1 fp.)
    pred_dict = {
        "boxes": torch.tensor(
            [
                [0, 0, 10, 10],
                [100, 100, 110, 110],
                [200, 200, 210, 210],
            ],
            dtype=torch.float32,
        ),
        "scores": torch.tensor([0.9, 0.9, 0.5], dtype=torch.float32),
        "labels": torch.tensor([0, 0, 0], dtype=torch.int32),
    }
    gt_dict = {
        "boxes": torch.tensor(
            [
                [2, 2, 10, 10],
                [300, 300, 310, 310],
                [400, 400, 410, 410],
            ],
            dtype=torch.float32,
        ),
        "labels": torch.tensor([0, 0, 0], dtype=torch.int32),
    }

    metric = F1Metric(
        num_classes=1, cmp_mode="iou", cmp_threshold=0.5, score_thresholds=[0.8]
    )
    metric.update([pred_dict], [gt_dict])
    f1 = metric.compute()
    assert abs(f1 - 0.4) < EPSILON

    metric = F1Metric(
        num_classes=1, cmp_mode="iou", cmp_threshold=0.5, score_thresholds=[0.4]
    )
    metric.update([pred_dict], [gt_dict])
    f1 = metric.compute()
    assert abs(f1 - 1 / 3) < EPSILON

    metric = F1Metric(
        num_classes=1, cmp_mode="iou", cmp_threshold=0.5, score_thresholds=[0.4, 0.8]
    )
    metric.update([pred_dict], [gt_dict])
    f1 = metric.compute()
    assert abs(f1 - 0.4) < EPSILON

    # With stricter IoU threshold, we should get 0 tp.
    metric = F1Metric(
        num_classes=1, cmp_mode="iou", cmp_threshold=0.95, score_thresholds=[0.8]
    )
    metric.update([pred_dict], [gt_dict])
    f1 = metric.compute()
    assert abs(f1 - 0) < EPSILON

    # Try distance threshold in same way (which compares centers).
    metric = F1Metric(
        num_classes=1, cmp_mode="distance", cmp_threshold=2, score_thresholds=[0.8]
    )
    metric.update([pred_dict], [gt_dict])
    f1 = metric.compute()
    assert abs(f1 - 0.4) < EPSILON

    metric = F1Metric(
        num_classes=1, cmp_mode="distance", cmp_threshold=0.5, score_thresholds=[0.8]
    )
    metric.update([pred_dict], [gt_dict])
    f1 = metric.compute()
    assert abs(f1 - 0) < EPSILON


def test_filters() -> None:
    """Features that do not match the filters are skipped."""
    metadata = SampleMetadata(
        window_group="",
        window_name="",
        window_bounds=(0, 0, 10, 10),
        crop_bounds=(0, 0, 10, 10),
        crop_idx=0,
        num_crops_in_window=1,
        time_range=None,
        projection=WGS84_PROJECTION,
        dataset_source=None,
    )
    features = [
        Feature(
            STGeometry(WGS84_PROJECTION, shapely.box(1, 1, 3, 3), None),
            {"cls": "a", "source": "other"},
        ),
        Feature(
            STGeometry(WGS84_PROJECTION, shapely.box(5, 5, 7, 7), None),
            {"cls": "a", "source": "keep"},
        ),
    ]
    task = DetectionTask(
        property_name="cls", classes=["a"], filters=[("source", "keep")]
    )
    _, target = task.process_inputs({"targets": features}, metadata)
    assert target["boxes"].tolist() == [[5, 5, 7, 7]]
