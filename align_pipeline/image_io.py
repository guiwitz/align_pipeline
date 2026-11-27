"""Image I/O for the pipeline: images are either one TIFF per (Time, Point), or
one OME-Zarr store per Point holding all its time points.

A filemap cell always holds a single string. For TIFF it is the file path; for
zarr it is a reference `<store>.zarr::t=<index>` to one time point of a store.
The Point of a zarr reference comes from `point_regex` applied to the store
name (e.g. `exp_Point3.zarr`), its Time is the index along the store's t axis.

Images are returned in the layout `read_tiff_file` gives for the equivalent
TIFF -- (Z, C, Y, X) with singleton Z/C dropped -- so the workers do not depend
on the storage format.

Zarr stores written by the pipeline are unsharded with one chunk per time
point, so parallel workers writing different time points of the same store
never touch the same file. Stores are created (and their metadata written) once
by the parent worker process before the parallel writes, see
`create_output_stores`. A store can be "padded" for images whose YX size varies
between time points (straightened worms): each frame is written in the top-left
corner of a fixed canvas and its real YX shape is stored in the `frame_shape`
array of the store, which `read_image` uses to crop it back.
"""

import logging
import os
import re
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import zarr
from align_toolbox.foundation import file_handling, image_handling
from tifffile import imwrite

ZARR_SUFFIX = ".zarr"
REF_SEP = "::t="
FRAME_SHAPE_ARRAY = "frame_shape"

# Axis order of the TIFF layout and of an OME-Zarr frame (the store without t).
_TIFF_ORDER = ("z", "c", "y", "x")
_OME_ORDER = ("c", "z", "y", "x")

_TIME_UNITS_IN_SECONDS = {
    "nanosecond": 1e-9,
    "microsecond": 1e-6,
    "millisecond": 1e-3,
    "second": 1.0,
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
}


# ---- References ----


def _unwrap(ref):
    # Filemap rows reach the workers as one-element lists; accept those too.
    if isinstance(ref, (list, tuple)) and len(ref) == 1:
        return ref[0]
    return ref


def is_zarr_ref(ref):
    ref = _unwrap(ref)
    return isinstance(ref, str) and REF_SEP in ref


def make_ref(store, t):
    return f"{os.fspath(store)}{REF_SEP}{int(t)}"


def parse_ref(ref):
    store, t = _unwrap(ref).rsplit(REF_SEP, 1)
    return store, int(t)


def output_ref(input_ref, output_dir):
    """Output counterpart of an input image in output_dir: same file name for a
    TIFF, the same time point of a same-named store for zarr."""
    input_ref = _unwrap(input_ref).strip()
    if is_zarr_ref(input_ref):
        store, t = parse_ref(input_ref)
        name = os.path.basename(os.path.normpath(store))
        return make_ref(os.path.join(output_dir, name), t)
    return os.path.join(output_dir, os.path.basename(input_ref))


def get_time_point(ref, time_regex=r"Time(\d+)", point_regex=r"Point(\d+)"):
    """(Time, Point) of an image. Raises ValueError if they cannot be found."""
    ref = _unwrap(ref)
    if not is_zarr_ref(ref):
        return file_handling.extract_time_point(ref, time_regex, point_regex)
    store, t = parse_ref(ref)
    match = re.search(point_regex, os.path.basename(os.path.normpath(store)))
    if match is None:
        raise ValueError(f"Could not extract point from store name {store}.")
    return t, int(match.group(1))


# ---- Store layout ----


def _open_image_array(store, mode="r"):
    root = zarr.open_group(store, mode=mode)
    multiscale = root.attrs["ome"]["multiscales"][0]
    axes = [axis["name"] for axis in multiscale["axes"]]
    if axes[0] != "t":
        raise ValueError(f"{store}: expected t as first axis, got {axes}")
    return root, root[multiscale["datasets"][0]["path"]], axes


def _frame_shapes(root):
    return root[FRAME_SHAPE_ARRAY] if FRAME_SHAPE_ARRAY in root else None


def n_timepoints(store):
    return _open_image_array(store)[1].shape[0]


def list_zarr_stores(dir_path):
    if not os.path.isdir(dir_path):
        return []
    return sorted(
        os.path.join(dir_path, name)
        for name in os.listdir(dir_path)
        if name.endswith(ZARR_SUFFIX) and os.path.isdir(os.path.join(dir_path, name))
    )


def _t_per_chunk_file(arr):
    # Time points stored in one chunk file (a whole shard when sharded).
    return (arr.shards or arr.chunks)[0]


def _chunk_dir(store, arr):
    # Directory of the chunk files of arr, or None for an encoding we do not
    # know how to inspect (then everything is assumed written).
    encoding = arr.metadata.chunk_key_encoding
    if getattr(encoding, "name", None) != "default" or encoding.separator != "/":
        return None
    return os.path.join(store, *arr.path.split("/"), "c")


def written_timepoints(store):
    """Time indices of a store that have data on disk. With sharding, every time
    point of an existing shard counts as written."""
    _, arr, _ = _open_image_array(store)
    chunk_dir = _chunk_dir(store, arr)
    if chunk_dir is None:
        return list(range(arr.shape[0]))
    if not os.path.isdir(chunk_dir):
        return []
    per_file = _t_per_chunk_file(arr)
    written = set()
    for name in os.listdir(chunk_dir):
        if name.isdigit():
            start = int(name) * per_file
            written.update(range(start, min(start + per_file, arr.shape[0])))
    return sorted(written)


def exists(ref):
    """Whether an image exists: the file for a TIFF, the time point's chunk for zarr."""
    ref = _unwrap(ref)
    if not is_zarr_ref(ref):
        return os.path.exists(ref)
    store, t = parse_ref(ref)
    if not os.path.isdir(store):
        return False
    try:
        _, arr, _ = _open_image_array(store)
    except Exception:
        return False
    if not 0 <= t < arr.shape[0]:
        return False
    chunk_dir = _chunk_dir(store, arr)
    if chunk_dir is None:
        return True
    return os.path.exists(os.path.join(chunk_dir, str(t // _t_per_chunk_file(arr))))


# ---- Reading ----


def _to_tiff_layout(frame, axes):
    present = [axis for axis in _TIFF_ORDER if axis in axes]
    frame = np.transpose(frame, [axes.index(axis) for axis in present])
    singleton = tuple(
        i
        for i, axis in enumerate(present)
        if axis in ("z", "c") and frame.shape[i] == 1
    )
    return np.squeeze(frame, axis=singleton)


def read_image(ref, channels_to_keep=None):
    """Read an image as `read_tiff_file` would, selecting channels_to_keep."""
    ref = _unwrap(ref)
    if not is_zarr_ref(ref):
        return image_handling.read_tiff_file(ref, channels_to_keep=channels_to_keep)

    store, t = parse_ref(ref)
    try:
        root, arr, axes = _open_image_array(store)
        index = [t] + [slice(None)] * (arr.ndim - 1)
        frame_axes = axes[1:]
        if isinstance(channels_to_keep, (int, np.integer)):
            channels_to_keep = [int(channels_to_keep)]
        if channels_to_keep and "c" in frame_axes and arr.shape[axes.index("c")] > 1:
            index[axes.index("c")] = list(channels_to_keep)
        frame = np.asarray(arr[tuple(index)])
        shapes = _frame_shapes(root)
        if shapes is not None:
            height, width = shapes[t]
            frame = frame[..., :height, :width]
    except Exception as e:
        raise ValueError(f"Error while reading image {ref} : {e}")
    return _to_tiff_layout(frame, frame_axes)


def spatial_shape(ref):
    """(Z, Y, X) of a zarr image, or (Y, X) without a z axis (or a single plane)."""
    _, arr, axes = _open_image_array(parse_ref(ref)[0])
    shape = dict(zip(axes, arr.shape))
    if shape.get("z", 1) > 1:
        return (shape["z"], shape["y"], shape["x"])
    return (shape["y"], shape["x"])


def n_channels(ref):
    ref = _unwrap(ref)
    if not is_zarr_ref(ref):
        image = image_handling.read_tiff_file(ref)
        return image.shape[-3] if image.ndim > 2 else 1
    _, arr, axes = _open_image_array(parse_ref(ref)[0])
    return arr.shape[axes.index("c")] if "c" in axes else 1


def check_if_stack(ref, channels_to_keep=None):
    """`check_if_stack` of align_toolbox: (is_stack, (z_dim, t_dim)). A zarr
    reference is a single time point, so t_dim is always 1."""
    ref = _unwrap(ref)
    if not is_zarr_ref(ref):
        return image_handling.check_if_stack(ref, channels_to_keep=channels_to_keep)
    _, arr, axes = _open_image_array(parse_ref(ref)[0])
    z_dim = arr.shape[axes.index("z")] if "z" in axes else 1
    return z_dim > 1, (z_dim, 1)


def _time_scale_in_seconds(root, axes):
    multiscale = root.attrs["ome"]["multiscales"][0]
    unit = multiscale["axes"][0].get("unit")
    scale = 1.0
    for transform in multiscale["datasets"][0].get("coordinateTransformations", []):
        if transform.get("type") == "scale":
            scale = transform["scale"][axes.index("t")]
    if unit not in _TIME_UNITS_IN_SECONDS:
        return None
    return scale * _TIME_UNITS_IN_SECONDS[unit]


def get_acquisition_date(ref):
    """Acquisition date of an image. For zarr: the `acquisition_dates` attribute
    (one per time point) if present, else the store's `acquisition_date` (of its
    first time point) plus t times the time increment."""
    ref = _unwrap(ref)
    if ref is None:
        return None
    if not is_zarr_ref(ref):
        return image_handling.get_acquisition_date(ref)
    store, t = parse_ref(ref)
    try:
        root, _, axes = _open_image_array(store)
        dates = root.attrs.get("acquisition_dates")
        if dates is not None:
            return datetime.fromisoformat(dates[t]) if dates[t] else None
        first_date = root.attrs.get("acquisition_date")
        increment = _time_scale_in_seconds(root, axes)
        if first_date is None or increment is None:
            return None
        return datetime.fromisoformat(first_date) + timedelta(seconds=t * increment)
    except Exception as e:
        print(f"Error extracting acquisition date from {ref}: {e}")
        return None


# ---- Filemaps ----


def get_dir_filemap(
    dir_path, time_regex=r"Time(\d+)", point_regex=r"Point(\d+)", only_written=True
):
    """Filemap (Time, Point, ImagePath) of a directory. A directory of zarr
    stores gives one row per time point of each store, Point taken from the
    store name; with only_written, time points without data are left null.
    Any other directory is handled by align_toolbox (one TIFF per row)."""
    stores = list_zarr_stores(dir_path)
    if not stores:
        return file_handling.get_dir_filemap(dir_path, time_regex, point_regex)

    rows = []
    for store in stores:
        name = os.path.basename(store)
        match = re.search(point_regex, name)
        if match is None:
            logging.warning(f"Skipping {name}: no point matching {point_regex}.")
            continue
        point = int(match.group(1))
        n_t = n_timepoints(store)
        written = set(written_timepoints(store)) if only_written else None
        rows.extend(
            {
                "Time": t,
                "Point": point,
                "ImagePath": (
                    make_ref(store, t) if written is None or t in written else None
                ),
            }
            for t in range(n_t)
        )
    filemap = pl.DataFrame(
        rows, schema={"Time": pl.Int64, "Point": pl.Int64, "ImagePath": pl.String}
    )
    return file_handling.fill_empty_timepoints(filemap)


def add_dir_to_experiment_filemap(
    experiment_filemap,
    dir_path,
    subdir_name,
    time_regex=r"Time(\d+)",
    point_regex=r"Point(\d+)",
):
    """`add_dir_to_experiment_filemap` of align_toolbox, for TIFF or zarr dirs."""
    subdir_filemap = get_dir_filemap(dir_path, time_regex, point_regex)
    subdir_filemap = subdir_filemap.rename({"ImagePath": subdir_name})
    if subdir_name in experiment_filemap.columns:
        experiment_filemap = experiment_filemap.drop(subdir_name)
    return experiment_filemap.join(subdir_filemap, on=["Time", "Point"], how="left")


# ---- Writing ----


def _ome_frame_axes(axes):
    # Frame axes in TIFF layout (e.g. "zcyx") -> OME order (e.g. "czyx").
    return [axis for axis in _OME_ORDER if axis in axes]


def _input_scales(input_ref):
    # Per-axis scale of the input store, to carry pixel size and time step over.
    try:
        root, _, axes = _open_image_array(parse_ref(input_ref)[0])
        multiscale = root.attrs["ome"]["multiscales"][0]
        for transform in multiscale["datasets"][0]["coordinateTransformations"]:
            if transform.get("type") == "scale":
                units = {a["name"]: a.get("unit") for a in multiscale["axes"]}
                return dict(zip(axes, transform["scale"])), units
    except Exception:
        pass
    return {}, {}


def _create_store(store, n_t, frame_shape, dtype, axes, padded, input_ref):
    scales, units = _input_scales(input_ref)
    store_axes = ["t", *axes]
    shape = (n_t, *frame_shape)
    root = zarr.open_group(store, mode="w")
    root.create_array(
        "s0",
        shape=shape,
        chunks=(1, *frame_shape),
        dtype=dtype,
        fill_value=0,
        dimension_names=store_axes,
    )
    if padded:
        root.create_array(
            FRAME_SHAPE_ARRAY,
            shape=(n_t, 2),
            chunks=(1, 2),
            dtype="int32",
            fill_value=0,
        )
    axis_types = {"t": "time", "c": "channel"}
    ome_axes = []
    for axis in store_axes:
        entry = {"name": axis, "type": axis_types.get(axis, "space")}
        if units.get(axis):
            entry["unit"] = units[axis]
        ome_axes.append(entry)
    # The YX of a padded store live in a new (straightened) frame, so the input
    # pixel size does not apply to them.
    scale = [
        float(scales.get(axis, 1.0)) if not (padded and axis in "yx") else 1.0
        for axis in store_axes
    ]
    root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [
            {
                "name": os.path.basename(os.path.normpath(store))[: -len(ZARR_SUFFIX)],
                "axes": ome_axes,
                "datasets": [
                    {
                        "path": "s0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": scale}
                        ],
                    }
                ],
            }
        ],
    }


def _grow_store(store, n_t):
    root, arr, _ = _open_image_array(store, mode="r+")
    if arr.shape[0] < n_t:
        arr.resize((n_t, *arr.shape[1:]))
        shapes = _frame_shapes(root)
        if shapes is not None:
            shapes.resize((n_t, 2))


def create_output_stores(
    input_refs, output_refs, frame_shape, dtype, axes, padded=False
):
    """Create the zarr stores the output_refs point to, before any parallel
    write. frame_shape/axes describe one time point in TIFF layout (axes e.g.
    "yx", "cyx", "zyx", "zcyx"); for a padded store frame_shape ends with the
    YX canvas. Each store gets as many time points as its input store. Existing
    stores are kept (and grown if the input gained time points), so that a
    partial run resumes. Does nothing for TIFF outputs."""
    axes = list(axes)
    if len(axes) != len(frame_shape):
        raise ValueError(f"axes {axes} do not match frame shape {frame_shape}")
    order = [axes.index(axis) for axis in _ome_frame_axes(axes)]
    ome_shape = tuple(int(frame_shape[i]) for i in order)
    ome_axes = _ome_frame_axes(axes)

    stores = {}
    for input_ref, out_ref in zip(input_refs, output_refs):
        if not is_zarr_ref(out_ref):
            continue
        input_ref = _unwrap(input_ref)
        store = parse_ref(out_ref)[0]
        n_t = parse_ref(out_ref)[1] + 1
        if is_zarr_ref(input_ref):
            n_t = max(n_t, n_timepoints(parse_ref(input_ref)[0]))
        previous = stores.get(store, (0, input_ref))
        stores[store] = (max(previous[0], n_t), previous[1])

    for store, (n_t, input_ref) in stores.items():
        if os.path.isdir(store):
            _, arr, existing_axes = _open_image_array(store)
            if (
                tuple(arr.shape[1:]) != ome_shape
                or existing_axes[1:] != ome_axes
                or arr.dtype != np.dtype(dtype)
            ):
                raise ValueError(
                    f"Existing store {store} has frame shape {arr.shape[1:]} "
                    f"({existing_axes}, {arr.dtype}) but {ome_shape} ({ome_axes}, "
                    f"{np.dtype(dtype)}) is needed. Delete it to recreate it."
                )
            _grow_store(store, n_t)
        else:
            os.makedirs(os.path.dirname(store), exist_ok=True)
            _create_store(store, n_t, ome_shape, dtype, ome_axes, padded, input_ref)


def _conform(image, frame_shape):
    # Fit image to the leading (non-YX) dims of the store frame. All-zero
    # placeholder images (written on failure) may have any leading shape.
    lead = tuple(frame_shape[:-2])
    if image.shape[:-2] == lead:
        return image
    if image.ndim >= 2 and int(np.prod(image.shape[:-2])) == int(np.prod(lead)):
        return image.reshape(lead + image.shape[-2:])
    if image.ndim >= 2 and not image.any():
        return np.zeros(lead + image.shape[-2:], dtype=image.dtype)
    raise ValueError(f"image of shape {image.shape} does not fit frame {frame_shape}")


def write_image(ref, image, **tiff_kwargs):
    """Write an image given in TIFF layout. TIFF outputs go through
    `tifffile.imwrite(**tiff_kwargs)`; zarr outputs into their (pre-created)
    store, cropped or padded to its YX size."""
    if not is_zarr_ref(ref):
        imwrite(ref, image, **tiff_kwargs)
        return

    # Write every chunk, even all-zero ones (empty masks), so that a written
    # time point can be told apart from a missing one. zarr reads this setting
    # when the array is opened.
    with zarr.config.set({"array.write_empty_chunks": True}):
        _write_zarr_frame(ref, np.asarray(image))


def _write_zarr_frame(ref, image):
    store, t = parse_ref(ref)
    root, arr, axes = _open_image_array(store, mode="r+")

    # TIFF layout of the stored frame, to bring image to the store's axis order.
    frame_axes = axes[1:]
    tiff_axes = [axis for axis in _TIFF_ORDER if axis in frame_axes]
    sizes = dict(zip(frame_axes, arr.shape[1:]))
    image = _conform(image, tuple(sizes[axis] for axis in tiff_axes))
    image = np.transpose(image, [tiff_axes.index(axis) for axis in frame_axes])

    height, width = image.shape[-2:]
    canvas_height, canvas_width = arr.shape[-2:]
    shapes = _frame_shapes(root)
    if (height, width) != (canvas_height, canvas_width):
        overflow = height > canvas_height or width > canvas_width
        if shapes is not None and overflow and image.any():
            logging.warning(
                f"{ref}: image of YX size {(height, width)} cropped to the canvas "
                f"{(canvas_height, canvas_width)}, increase straightening_canvas_shape."
            )
        frame = np.zeros(arr.shape[1:], dtype=arr.dtype)
        height, width = min(height, canvas_height), min(width, canvas_width)
        frame[..., :height, :width] = image[..., :height, :width]
        image = frame

    arr[t] = image.astype(arr.dtype, copy=False)
    if shapes is not None:
        shapes[t] = (height, width)
