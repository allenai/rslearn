"""Integration tests for PerPixelRegressionTask and PerPixelRegressionHead."""

import json
import pathlib

import numpy as np
import pytest
from upath import UPath

from rslearn.arg_parser import RslearnArgumentParser
from rslearn.const import WGS84_PROJECTION
from rslearn.dataset import Dataset, Window
from rslearn.dataset.window_data_storage.per_item_group import (
    PerItemGroupStorageFactory,
)
from rslearn.lightning_cli import RslearnLightningCLI
from rslearn.train.data_module import RslearnDataModule
from rslearn.train.lightning_module import RslearnLightningModule
from rslearn.utils.jsonargparse import init_jsonargparse
from rslearn.utils.raster_array import RasterArray
from rslearn.utils.raster_format import GeotiffRasterFormat


@pytest.fixture
def regression_dataset(tmp_path: pathlib.Path) -> Dataset:
    """Create a sample dataset with raster input, targets, and output layers.

    The dataset has:
    - An "image" layer with a single-band raster image (input)
    - A "targets" layer with regression target values
    - A "predictions" layer to store the output regression predictions
    """
    ds_path = UPath(tmp_path)

    dataset_config = {
        "layers": {
            "image": {
                "type": "raster",
                "band_sets": [
                    {
                        "dtype": "uint8",
                        "bands": ["band"],
                    }
                ],
            },
            "targets": {
                "type": "raster",
                "band_sets": [
                    {
                        "dtype": "float32",
                        "bands": ["value"],
                    }
                ],
            },
            "predictions": {
                "type": "raster",
                "band_sets": [
                    {
                        "dtype": "float32",
                        "bands": ["value"],
                    }
                ],
            },
        },
    }
    ds_path.mkdir(parents=True, exist_ok=True)
    with (ds_path / "config.json").open("w") as f:
        json.dump(dataset_config, f)
    dataset = Dataset(ds_path)

    # Create a window with a 32x32 image (minimum size for Swin).
    window = Window(
        storage=dataset.storage,
        group="default",
        name="default",
        projection=WGS84_PROJECTION,
        bounds=(0, 0, 32, 32),
        time_range=None,
        data_factory=PerItemGroupStorageFactory(),
    )
    window.save()

    # Add a simple input image.
    image = np.random.randint(0, 255, size=(1, 32, 32), dtype=np.uint8)
    layer_name = "image"
    with window.data.open_layer_writer(layer_name) as writer:
        writer.write_raster(
            ["band"],
            GeotiffRasterFormat(),
            window.projection,
            window.bounds,
            RasterArray(chw_array=image),
        )
    window.mark_layer_completed(layer_name)

    # Add regression target values (float values between 0 and 1).
    targets = np.random.rand(1, 32, 32).astype(np.float32)
    layer_name = "targets"
    with window.data.open_layer_writer(layer_name) as writer:
        writer.write_raster(
            ["value"],
            GeotiffRasterFormat(),
            window.projection,
            window.bounds,
            RasterArray(chw_array=targets),
        )
    window.mark_layer_completed(layer_name)

    return dataset


@pytest.fixture
def regression_model_config() -> dict:
    """Model config using Swin-Tiny for per-pixel regression."""
    return {
        "model": {
            "class_path": "rslearn.train.lightning_module.RslearnLightningModule",
            "init_args": {
                "model": {
                    "class_path": "rslearn.models.singletask.SingleTaskModel",
                    "init_args": {
                        "encoder": [
                            {
                                "class_path": "rslearn.models.swin.Swin",
                                "init_args": {
                                    "input_channels": 1,
                                    "arch": "swin_v2_t",
                                    # Output multi-scale feature maps for UNet decoder.
                                    "output_layers": [1, 3, 5, 7],
                                },
                            }
                        ],
                        "decoder": [
                            {
                                "class_path": "rslearn.models.unet.UNetDecoder",
                                "init_args": {
                                    # in_channels matches Swin-Tiny output_layers=[1,3,5,7]
                                    "in_channels": [
                                        [4, 96],
                                        [8, 192],
                                        [16, 384],
                                        [32, 768],
                                    ],
                                    "out_channels": 1,
                                },
                            },
                            {
                                "class_path": "rslearn.train.tasks.per_pixel_regression.PerPixelRegressionHead",
                                "init_args": {
                                    "loss_mode": "mse",
                                    "use_sigmoid": True,
                                },
                            },
                        ],
                    },
                },
                "optimizer": {"class_path": "rslearn.train.optimizer.AdamW"},
            },
        },
        "data": {
            "class_path": "rslearn.train.data_module.RslearnDataModule",
            "init_args": {
                "path": "${DATASET_PATH}",
                "inputs": {
                    "image": {
                        "data_type": "raster",
                        "layers": ["image"],
                        "bands": ["band"],
                        "passthrough": True,
                        "dtype": "FLOAT32",
                    },
                    "targets": {
                        "data_type": "raster",
                        "layers": ["targets"],
                        "bands": ["value"],
                        "passthrough": True,
                        "dtype": "FLOAT32",
                    },
                },
                "task": {
                    "class_path": "rslearn.train.tasks.per_pixel_regression.PerPixelRegressionTask",
                },
                "batch_size": 1,
            },
        },
        "trainer": {
            "max_epochs": 1,
            "callbacks": [
                {
                    "class_path": "rslearn.train.prediction_writer.RslearnWriter",
                    "init_args": {
                        "path": "${DATASET_PATH}",
                        "output_layer": "predictions",
                    },
                }
            ],
        },
    }


def test_per_pixel_regression_prediction_writes_to_dataset(
    regression_dataset: Dataset,
    regression_model_config: dict,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that per-pixel regression model config can be parsed and predictions are written.

    This test:
    1. Parses a model config via RslearnLightningCLI
    2. Runs prediction with predict subcommand.
    3. Verifies predictions are written to the dataset
    """
    init_jsonargparse()

    # Write config to file.
    tmp_fname = tmp_path / "regression_model.yaml"
    with tmp_fname.open("w") as f:
        json.dump(regression_model_config, f)

    monkeypatch.setenv("DATASET_PATH", str(regression_dataset.path))
    RslearnLightningCLI(
        model_class=RslearnLightningModule,
        datamodule_class=RslearnDataModule,
        args=["predict", "--config", str(tmp_fname)],
        subclass_mode_model=True,
        subclass_mode_data=True,
        save_config_kwargs={"overwrite": True},
        parser_class=RslearnArgumentParser,
    )

    # Verify that predictions were written to the dataset.
    window = regression_dataset.load_windows()[0]
    assert window.is_layer_completed("predictions")
    array = window.data.read_raster(
        "predictions",
        ["value"],
        GeotiffRasterFormat(),
    ).get_chw_array()
    assert array.shape == (1, 32, 32)


def test_per_pixel_regression_training(
    regression_dataset: Dataset,
    regression_model_config: dict,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that per-pixel regression model can be trained for one epoch.

    This test:
    1. Parses a model config via RslearnLightningCLI
    2. Runs training with fit subcommand for 1 epoch.
    3. Verifies training completed successfully
    """
    init_jsonargparse()

    # Write config to file.
    tmp_fname = tmp_path / "regression_training.yaml"
    with tmp_fname.open("w") as f:
        json.dump(regression_model_config, f)

    monkeypatch.setenv("DATASET_PATH", str(regression_dataset.path))
    RslearnLightningCLI(
        model_class=RslearnLightningModule,
        datamodule_class=RslearnDataModule,
        # Training this model on MPS aborts in a Metal convolution kernel.
        args=["fit", "--config", str(tmp_fname), "--trainer.accelerator=cpu"],
        subclass_mode_model=True,
        subclass_mode_data=True,
        save_config_kwargs={"overwrite": True},
        parser_class=RslearnArgumentParser,
    )

    # If we get here without exception, training completed successfully.
