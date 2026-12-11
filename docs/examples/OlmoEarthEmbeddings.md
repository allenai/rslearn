## Computing Embeddings using OlmoEarth

This tutorial shows how to compute OlmoEarth embeddings on a target location and time
of interest. We will use rslearn to materialize satellite images that we will then pass
to the OlmoEarth encoder. For an introduction to rslearn, see
[the main README](https://github.com/allenai/rslearn/blob/master/README.md) and [CoreConcepts](../CoreConcepts.md).

The configuration below follows the recipe used to compute the OlmoEarth v1.3 annual
embeddings. It applies the `OlmoEarth-v1_3-Base` model on twelve 30-day mosaics for
each of three modalities: Sentinel-2, Sentinel-1, and Landsat 8/9. It uses Searchlight
inference (neighborhood attention on larger tiles than seen during pre-training), and
the output is a 128-dimensional embedding per 10 m pixel.

We proceed in three steps:

1. [Create windows](#create-windows): create an rslearn dataset and add windows that define the spatiotemporal
   boxes for which we want to compute embeddings.
2. [Materialize](#materialize-satellite-images): download, re-project, and crop satellite images to align with the windows.
3. [Compute embeddings](#compute-and-save-embeddings): initialize the OlmoEarth pre-trained model and compute and save embeddings.

## Create Windows

First, create a new folder to contain the rslearn dataset (e.g. `./dataset`), and copy
this dataset configuration file to `./dataset/config.json`. It obtains Sentinel-2,
Sentinel-1, and Landsat 8/9 satellite images as twelve 30-day mosaics, identical in
format to those used for pre-training:

```
{
  "layers": {
    "landsat": {
      "band_sets": [{
          "bands": ["B8", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"],
          "dtype": "uint16"
      }],
      "data_source": {
        "class_path": "rslearn.data_sources.aws_landsat.LandsatOliTirs",
        "init_args": {
          "metadata_cache_dir": "cache/landsat",
          "sort_by": "cloud_cover"
        },
        "ingest": false,
        "query_config": {
          "max_matches": 12,
          "period_duration": "30d",
          "space_mode": "MOSAIC"
        }
      },
      "type": "raster"
    },
    "sentinel1": {
      "band_sets": [{
          "bands": ["vv", "vh"],
          "dtype": "float32"
      }],
      "data_source": {
        "class_path": "rslearn.data_sources.planetary_computer.Sentinel1",
        "init_args": {
          "query": {
            "sar:instrument_mode": {"eq": "IW"},
            "sar:polarizations": {"eq": ["VV", "VH"]}
          }
        },
        "ingest": false,
        "query_config": {
          "max_matches": 12,
          "period_duration": "30d",
          "space_mode": "MOSAIC"
        }
      },
      "type": "raster"
    },
    "sentinel2_l2a": {
      "band_sets": [{
          "bands": ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"],
          "dtype": "uint16"
      }],
      "data_source": {
        "class_path": "rslearn.data_sources.planetary_computer.Sentinel2",
        "init_args": {
          "harmonize": true,
          "sort_by": "eo:cloud_cover"
        },
        "ingest": false,
        "query_config": {
          "max_matches": 12,
          "period_duration": "30d",
          "space_mode": "MOSAIC"
        }
      },
      "type": "raster"
    }
  }
}
```

Now, create a window corresponding to the spatiotemporal box of interest. We use a
10 m/pixel resolution and UTM projection since that matches what was used for
pre-training.

```
export DATASET_PATH=./dataset
rslearn dataset add_windows --root $DATASET_PATH --group default --name default --utm --resolution 10 --src_crs EPSG:4326 --box=-122.4,47.6,-122.3,47.7 --start 2024-01-01T00:00:00+00:00 --end 2025-01-01T00:00:00+00:00
```

Above, the `--box` argument is in the form `lon1,lat1,lon2,lat2`.

The annual embeddings use a one-year time range starting on January 1, which is also
the maximum time range used during pre-training. The dataset configuration creates one
image mosaic per 30-day period, up to twelve, which the model configuration below
expects (`period_duration` and `max_matches` must agree between the two). Where
possible, we recommend a one-year time range. For features that change more quickly, it
may make sense to use a shorter time range. To compute embeddings on a specific
satellite image, narrow the time range to the minute around that image's timestamp.
One mosaic per 30-day period matches pre-training and is recommended, but you could try
obtaining images more frequently by shortening the period in both configurations.

If the box exceeds 10 km x 10 km, we recommend passing `--grid_size` to create multiple
windows that are each limited to 1024x1024:

```
rslearn dataset add_windows --root $DATASET_PATH --group default --name default --utm --resolution 10 --src_crs EPSG:4326 --box=-122.6,47.4,-122.1,47.9 --start 2024-01-01T00:00:00+00:00 --end 2025-01-01T00:00:00+00:00 --grid_size 1024
```

Pixels at the edge of a window see context from only one side. The v1.3 annual
embeddings ran each window with a 48-pixel margin on every side and kept only the
central area, and we recommend the same: draw the box 480 m larger than your area of
interest on each side, and ignore the outer 48 pixels of the output.

## Materialize Satellite Images

Now, we can use rslearn to materialize the satellite images for the window(s):

```
rslearn dataset prepare --root $DATASET_PATH --workers 32 --retry-max-attempts 5 --retry-backoff-seconds 5
rslearn dataset materialize --root $DATASET_PATH --workers 32 --no-use-initial-job --retry-max-attempts 5 --retry-backoff-seconds 5
```

The Landsat data source reads the
[`usgs-landsat` requester pays bucket](https://registry.opendata.aws/usgs-landsat/), so
it needs AWS credentials: set the `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`
environment variables. Sentinel-1 and Landsat are best-effort inputs: the model
configuration marks them optional, so windows without them still get embeddings. To
skip Landsat, add `--enabled-layers sentinel2_l2a,sentinel1` to both commands. For
most tasks we find that OlmoEarth produces high-quality embeddings from Sentinel-2 and
Sentinel-1 alone.

If you used a single window, then the first Sentinel-2 L2A GeoTIFF should appear here:

```
qgis $DATASET_PATH/windows/default/default/layers/sentinel2_l2a/B01_B02_B03_B04_B05_B06_B07_B08_B8A_B09_B11_B12/geotiff.tif
```

With multiple timesteps, you should see folders like `layers/sentinel2_l2a.1`, `layers/sentinel2_l2a.2`, and so on.

## Compute and Save Embeddings

Now we can create a model configuration file that will compute and save the embeddings
for each window. Save this model config as `model.yaml`:

```yaml
model:
  class_path: rslearn.train.lightning_module.RslearnLightningModule
  init_args:
    model:
      class_path: rslearn.models.singletask.SingleTaskModel
      init_args:
        encoder:
          # Assigns images to a fixed grid of 30-day periods from the window's start.
          - class_path: rslearn.models.olmoearth_pretrain.model_period_timestamps.OlmoEarthPeriodTimestamps
            init_args:
              model_id: OLMOEARTH_V1_3_BASE
              # Output the 128-dim distilled embedding instead of the 768-dim
              # encoder tokens. Its first 64 dims are a trained Matryoshka prefix.
              use_location_token_output: true
              projected_location_token_dim: 128
              embedding_size: 128
              # Token size, 2x2 pixels. The output resolution is set by
              # location_query_patch_size below.
              patch_size: 2
              # Normalizes the inputs inside the model, so no normalization
              # transform is needed.
              normalize: true
              autocast_dtype: bfloat16
              # Must match the layers' query_config in the dataset config.
              period_duration: "30 days, 0:00:00"
              max_matches: 12
              compile_model: true
              sdpa_backends: ["cudnn", "flash", "efficient", "math"]
              forward_kwargs:
                # One embedding per 10 m pixel.
                location_query_patch_size: 1
                # Searchlight enables neighborhood attention when computing
                # embeddings. Combined with larger input crops that overlap by more
                # than the neighborhood size, it eliminates seams between crops.
                searchlight:
                  class_path: olmoearth_pretrain_minimal.olmoearth_pretrain_v1.nn.searchlight.SearchlightSettings
                  init_args:
                    neighborhood_attention_size_px: 16
                    compile: true
        decoder:
          # The EmbeddingHead is a wrapper that works with EmbeddingTask below
          # to save the embeddings computed by the encoder.
          - class_path: rslearn.train.tasks.embedding.EmbeddingHead
    # The optimizer here is not used but needs to be passed.
    optimizer:
      class_path: rslearn.train.optimizer.AdamW
data:
  class_path: rslearn.train.data_module.RslearnDataModule
  init_args:
    path: ${DATASET_PATH}
    inputs:
      # load_all_item_groups reads every 30-day mosaic materialized above, so
      # the layer list does not depend on the time range.
      sentinel2_l2a:
        data_type: "raster"
        layers: ["sentinel2_l2a"]
        # This is the band order expected by OlmoEarth.
        bands: ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12", "B01", "B09"]
        passthrough: true
        dtype: FLOAT32
        load_all_layers: true
        load_all_item_groups: true
      sentinel1:
        data_type: "raster"
        layers: ["sentinel1"]
        bands: ["vv", "vh"]
        passthrough: true
        dtype: FLOAT32
        load_all_layers: true
        load_all_item_groups: true
        required: false
      # Comment out this input to skip Landsat.
      landsat:
        data_type: "raster"
        layers: ["landsat"]
        # This is the band order expected by OlmoEarth.
        bands: ["B8", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B9", "B10", "B11"]
        passthrough: true
        dtype: FLOAT32
        load_all_layers: true
        load_all_item_groups: true
        required: false
    task:
      # The EmbeddingTask is a dummy task setup so that the output feature map
      # can be written to the rslearn dataset during `model predict`.
      class_path: rslearn.train.tasks.embedding.EmbeddingTask
    batch_size: 1
    num_workers: 16
    default_config:
      # Sliding-window inference crop size. You may need to reduce this depending on
      # the available GPU memory.
      crop_size: 384
      transforms:
        # The model's normalization expects Sentinel-1 in decibels.
        - class_path: rslearn.train.transforms.sentinel1.Sentinel1ToDecibels
          init_args:
            selectors: ["sentinel1"]
            skip_missing: true
    predict_config:
      load_all_crops: true
      overlap_pixels: 32
      skip_targets: true
trainer:
  callbacks:
   # The RslearnWriter will write our embeddings to a layer in the rslearn
   # dataset.
    - class_path: rslearn.train.prediction_writer.RslearnWriter
      init_args:
        # This references the "embeddings" layer that we will add to our dataset
        # config file to store the embeddings.
        output_layer: embeddings
        merger:
          # The RasterMerger will merge the outputs across the different
          # sliding-window crops that pertain to the same rslearn windows.
          class_path: rslearn.train.prediction_writer.RasterMerger
          init_args:
            # The output is at the input resolution (location_query_patch_size
            # 1), so the overlap matches predict_config's overlap_pixels and
            # there is no downsampling.
            overlap_pixels: 32
            downsample_factor: 1
```

The model config uses `EmbeddingTask` and `RslearnWriter` to write the embeddings to a
layer called "embeddings" in the rslearn dataset. We need to add this layer to our
dataset configuration file:

```jsonc
{
  "layers": {
    // ...
    "embeddings": {
      "band_sets": [{
          "dtype": "float32",
          "num_bands": 128
      }],
      "type": "raster"
    }
  }
}
```

Finally, we can run the `model predict` command.

```
rslearn model predict --config model.yaml
# If it runs out of GPU memory, reduce the crop size, e.g. to 256 or 128. We recommend
# using the largest crop size that fits in GPU memory to minimize overhead due to
# overlap between crops.
rslearn model predict --config model.yaml --data.init_args.default_config.crop_size=256
```

You can visualize the output embeddings in qgis:

```
qgis $DATASET_PATH/windows/default/default/layers/embeddings/*/geotiff.tif
```

The published annual embeddings store these values as int8 to save space: each value
`x` becomes `q = round(127.5 * sign(x) * sqrt(|x|))`, clipped to [-127, 127], with
-128 reserved for nodata. To compare against them, dequantize with
`x = sign(q) * (|q| / 127.5) ** 2`.

## Fit a Downstream Head From Saved Embeddings

Once the embeddings are written to the `"embeddings"` layer, you can train a
lightweight head model using those precomputed features.

The key is that you usually do **not** want to list every embedding band in the model
config (e.g. all 128). Instead, set `use_all_bands_in_order_of_band_set_idx` to the
target band set index so rslearn uses all band names from that band set in
dataset-config order:

```yaml
data:
  class_path: rslearn.train.data_module.RslearnDataModule
  init_args:
    path: ${DATASET_PATH}
    inputs:
      embeddings:
        data_type: "raster"
        layers: ["embeddings"]
        use_all_bands_in_order_of_band_set_idx: 0
        passthrough: true
        dtype: FLOAT32
      targets:
        data_type: "vector"
        layers: ["label"]
        required: true
        is_target: true
```
