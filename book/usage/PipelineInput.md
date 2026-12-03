# Pipeline Input

The pipeline takes as input an experiment directory and a configuration file. The experiment directory should contain raw images stored in a single subdirectory (e.g. 'raw'). If this raw directory itself contains subdirectories, the pipeline will process them independently and mirror this structure in its output. Information on how to build the configuration file can be found in the [Running your first pipeline](https://spsalmon.github.io/align_pipeline/getting-started/runningfirstpipeline/) section.

The raw images should be in OME-TIFF format. Most importantly, all images for a given position at a given time should be stored in the same N-dimension OME-TIFF file. All file names should contain a unique identifier for the position (e.g. Point1, Point2, etc.) and for the time (e.g. Time1, Time2, etc.). The pipeline will use regular expressions to extract those indices from the file names, so you can adapt the naming scheme to your needs as long as you provide the right regular expressions in the configuration file.

## OME-Zarr input

Alternatively, the raw directory can hold one OME-Zarr store per position, containing all its time points, e.g. `experiment_Point0.zarr`, `experiment_Point1.zarr` (as written by [tiffseries2zarr](https://github.com/guiwitz/tiffseries2zarr)). The arrays are `(t, c, y, x)` or `(t, c, z, y, x)`, chunked and optionally sharded as you like.

- The position is extracted from the store name with **point_regex**. The time of an image is its index along the `t` axis (0, 1, 2, ...), so **time_regex** is not used.
- In the filemap, an image is referenced as `<store>.zarr::t=<index>`.
- The image outputs of the building blocks (segmentation, straightening) are written in the same way: one OME-Zarr store per position, with the same name as the input store, in the block's output folder. These stores are not sharded and hold one chunk per time point, so that time points can be written in parallel. As before, time points that were already processed are skipped unless the block is rerun.
- Straightened images change size between time points, so they are written into a fixed canvas (see **straightening_canvas_shape** in the straightening block) and cropped back to their real size when read by the pipeline.
- **ExperimentTime** is computed from the `acquisition_dates` attribute of the store (one ISO date per time point) if present, else from its `acquisition_date` attribute plus the time step of the `t` axis.

Custom building blocks receive these references in the filemap too. They can read and write them with `align_pipeline.image_io.read_image` and `write_image`.

### One store per time point

The raw directory can instead hold one OME-Zarr store per time point, containing all its positions, e.g. `Time100.zarr`, `Time101.zarr` (as written by tiffseries2zarr with `group_by="time"`). The arrays are `(p, c, y, x)` or `(p, c, z, y, x)`.

- The time is extracted from the store name with **time_regex**. The position of an image is extracted with **point_regex** from its label in the `positions` attribute of the store (e.g. `{"Point": 3}` is read as `Point3`), and is its index along the `p` axis if there is no such label.
- In the filemap, an image is referenced as `<store>.zarr::p=<index>`, and the image outputs are one store per time point with the same name as the input store.
- **ExperimentTime** is computed from the `acquisition_date` attribute of the store (or `acquisition_dates`, one ISO date per position).

To process such an experiment time point by time point, e.g. as it is acquired, use `tools/run_timepoint.py`:

```bash
python tools/run_timepoint.py /path/to/dataset/Time100.zarr -c config.yaml -e /path/to/experiment
```

It links the store into the raw directory of the experiment (`--copy` copies it instead) and runs the pipeline (in-process for the local backend, through `scripts/run_pipeline.sh` for slurm). Each run adds the new time point to the filemap, and the segmentation and straightening blocks skip the images that are already processed. Blocks writing a report (morphology, fluorescence quantification, quality control, molt detection) are skipped once their report exists, so set their `rerun_...` option to `True` for their report to cover every time point. Do not run the script on the same experiment for two time points at once, as the runs share its filemap.

If your experiment contains different imaging modalities (e.g. a Z-stack every hour and a picture of each worm every 10 minutes), you should split them in different raw directories (e.g. raw and raw_stack). You can then run a pipeline for each of those directories and merge them at the end simply by joining the two dataframes.
