"""Image I/O for the pipeline: images are either one TIFF per (Time, Point), or
OME-Zarr stores in one of two layouts:

- one store per Point holding all its time points along a first `t` axis,
- one store per Time holding all its positions along a first `p` axis.

A filemap cell always holds a single string. For TIFF it is the file path; for
zarr it is a reference `<store>.zarr::t=<index>` (per-Point store) or
`<store>.zarr::p=<index>` (per-Time store) to one frame of a store. For a
per-Point store, Point comes from `point_regex` applied to the store name (e.g.
`exp_Point3.zarr`) and Time is the index along t. For a per-Time store, Time
comes from `time_regex` applied to the store name (e.g. `exp_Time100.zarr`) and
Point from `point_regex` applied to the label of the position in the store's
`positions` attribute (e.g. `{"Point": 3}` -> "Point3"), else the p index.

Images are returned in the layout `read_tiff_file` gives for the equivalent
TIFF -- (Z, C, Y, X) with singleton Z/C dropped -- so the workers do not depend
on the storage format.

Zarr stores written by the pipeline have the layout of their input store, are
unsharded and hold one chunk per frame, so parallel workers writing different
frames of the same store never touch the same file. Stores are created (and
their metadata written) once by the parent worker process before the parallel
writes, see `create_output_stores`. A store can be "padded" for images whose YX
size varies between frames (straightened worms): each frame is written in the
top-left corner of a fixed canvas and its real YX shape is stored in the
`frame_shape` array of the store, which `read_image` uses to crop it back.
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
POSITION_REF_SEP = "::p="
# Leading axis of a store -> separator of its references.
_REF_SEPS = {"t": REF_SEP, "p": POSITION_REF_SEP}
FRAME_SHAPE_ARRAY = "frame_shape"
POSITIONS_ATTR = "positions"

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
    return isinstance(ref, str) and any(sep in ref for sep in _REF_SEPS.values())


def make_ref(store, index, axis="t"):
    """Reference to frame index of store along its leading axis ("t" or "p")."""
    return f"{os.fspath(store)}{_REF_SEPS[axis]}{int(index)}"


def parse_ref_axis(ref):
    """(store, leading axis, index) of a zarr reference."""
    ref = _unwrap(ref)
    for axis, sep in _REF_SEPS.items():
        if sep in ref:
            store, index = ref.rsplit(sep, 1)
            return store, axis, int(index)
    raise ValueError(f"{ref} is not a zarr reference.")


def parse_ref(ref):
    """(store, index) of a zarr reference, index along the store's leading axis."""
    store, _, index = parse_ref_axis(ref)
    return store, index


def output_ref(input_ref, output_dir):
    """Output counterpart of an input image in output_dir: same file name for a
    TIFF, the same frame of a same-named store for zarr."""
    input_ref = _unwrap(input_ref).strip()
    if is_zarr_ref(input_ref):
        store, axis, index = parse_ref_axis(input_ref)
        name = os.path.basename(os.path.normpath(store))
        return make_ref(os.path.join(output_dir, name), index, axis)
    return os.path.join(output_dir, os.path.basename(input_ref))


def _store_name(store):
    return os.path.basename(os.path.normpath(store))


def _position_points(root, point_regex):
    """Point of each position of a per-Time store: point_regex applied to the
    position label (e.g. {"Point": 3} -> "Point3"), else the p index."""
    n_positions = _image_array(root)[0].shape[0]
    labels = root.attrs.get(POSITIONS_ATTR) or []
    points = []
    for p in range(n_positions):
        label = labels[p] if p < len(labels) else None
        if isinstance(label, dict):
            label = "_".join(f"{key}{value}" for key, value in label.items())
        match = re.search(point_regex, str(label)) if label is not None else None
        points.append(int(match.group(1)) if match else p)
    return points


def _store_time(store, time_regex):
    match = re.search(time_regex, _store_name(store))
    if match is None:
        raise ValueError(f"Could not extract time from store name {store}.")
    return int(match.group(1))


def get_time_point(ref, time_regex=r"Time(\d+)", point_regex=r"Point(\d+)"):
    """(Time, Point) of an image. Raises ValueError if they cannot be found."""
    ref = _unwrap(ref)
    if not is_zarr_ref(ref):
        return file_handling.extract_time_point(ref, time_regex, point_regex)
    store, axis, index = parse_ref_axis(ref)
    if axis == "p":
        root = zarr.open_group(store, mode="r")
        return (
            _store_time(store, time_regex),
            _position_points(root, point_regex)[index],
        )
    match = re.search(point_regex, _store_name(store))
    if match is None:
        raise ValueError(f"Could not extract point from store name {store}.")
    return index, int(match.group(1))


# ---- Store layout ----


def _image_array(root):
    multiscale = root.attrs["ome"]["multiscales"][0]
    axes = [axis["name"] for axis in multiscale["axes"]]
    return root[multiscale["datasets"][0]["path"]], axes


def _open_image_array(store, mode="r"):
    """(root group, image array, axis names) of a store. The leading axis of the
    array (t or p) indexes the frames the references point to."""
    root = zarr.open_group(store, mode=mode)
    arr, axes = _image_array(root)
    if axes[0] not in _REF_SEPS or any(axis in axes[1:] for axis in _REF_SEPS):
        raise ValueError(
            f"{store}: expected t or p as first (and only leading) axis, got {axes}"
        )
    return root, arr, axes


def _frame_shapes(root):
    return root[FRAME_SHAPE_ARRAY] if FRAME_SHAPE_ARRAY in root else None


def leading_axis(store):
    """Leading axis of a store: "t" (one store per Point) or "p" (per Time)."""
    return _open_image_array(store)[2][0]


def n_frames(store):
    """Number of frames of a store along its leading axis."""
    return _open_image_array(store)[1].shape[0]


def list_zarr_stores(dir_path):
    if not os.path.isdir(dir_path):
        return []
    return sorted(
        os.path.join(dir_path, name)
        for name in os.listdir(dir_path)
        if name.endswith(ZARR_SUFFIX) and os.path.isdir(os.path.join(dir_path, name))
    )


def _frames_per_chunk_file(arr):
    # Frames stored in one chunk file (a whole shard when sharded).
    return (arr.shards or arr.chunks)[0]


def _chunk_dir(store, arr):
    # Directory of the chunk files of arr, or None for an encoding we do not
    # know how to inspect (then everything is assumed written).
    encoding = arr.metadata.chunk_key_encoding
    if getattr(encoding, "name", None) != "default" or encoding.separator != "/":
        return None
    return os.path.join(store, *arr.path.split("/"), "c")


def written_frames(store):
    """Indices along the leading axis of a store that have data on disk. With
    sharding, every frame of an existing shard counts as written."""
    _, arr, _ = _open_image_array(store)
    chunk_dir = _chunk_dir(store, arr)
    if chunk_dir is None:
        return list(range(arr.shape[0]))
    if not os.path.isdir(chunk_dir):
        return []
    per_file = _frames_per_chunk_file(arr)
    written = set()
    for name in os.listdir(chunk_dir):
        if name.isdigit():
            start = int(name) * per_file
            written.update(range(start, min(start + per_file, arr.shape[0])))
    return sorted(written)


def exists(ref):
    """Whether an image exists: the file for a TIFF, the frame's chunk for zarr."""
    ref = _unwrap(ref)
    if not is_zarr_ref(ref):
        return os.path.exists(ref)
    store, axis, index = parse_ref_axis(ref)
    if not os.path.isdir(store):
        return False
    try:
        _, arr, axes = _open_image_array(store)
    except Exception:
        return False
    if axes[0] != axis or not 0 <= index < arr.shape[0]:
        return False
    chunk_dir = _chunk_dir(store, arr)
    if chunk_dir is None:
        return True
    chunk_file = str(index // _frames_per_chunk_file(arr))
    return os.path.exists(os.path.join(chunk_dir, chunk_file))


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
    reference is a single frame, so t_dim is always 1."""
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
    (one per frame) if present. Else, for a per-Time store, its
    `acquisition_date`; for a per-Point store, its `acquisition_date` (of its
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
        if axes[0] == "p":
            return datetime.fromisoformat(first_date) if first_date else None
        increment = _time_scale_in_seconds(root, axes)
        if first_date is None or increment is None:
            return None
        return datetime.fromisoformat(first_date) + timedelta(seconds=t * increment)
    except Exception as e:
        print(f"Error extracting acquisition date from {ref}: {e}")
        return None


# ---- Filemaps ----


def _store_rows(store, time_regex, point_regex, only_written):
    # (Time, Point, ref) of each frame of a store, ref None if not written.
    root, arr, axes = _open_image_array(store)
    axis = axes[0]
    if axis == "p":
        time = _store_time(store, time_regex)
        keys = [(time, point) for point in _position_points(root, point_regex)]
    else:
        match = re.search(point_regex, _store_name(store))
        if match is None:
            raise ValueError(f"no point matching {point_regex}")
        keys = [(t, int(match.group(1))) for t in range(arr.shape[0])]
    written = set(written_frames(store)) if only_written else None
    return [
        {
            "Time": time,
            "Point": point,
            "ImagePath": (
                make_ref(store, index, axis)
                if written is None or index in written
                else None
            ),
        }
        for index, (time, point) in enumerate(keys)
    ]


def get_dir_filemap(
    dir_path, time_regex=r"Time(\d+)", point_regex=r"Point(\d+)", only_written=True
):
    """Filemap (Time, Point, ImagePath) of a directory. A directory of zarr
    stores gives one row per frame of each store: per time point of a per-Point
    store (Point from the store name), or per position of a per-Time store (Time
    from the store name). With only_written, frames without data are left null.
    Any other directory is handled by align_toolbox (one TIFF per row)."""
    stores = list_zarr_stores(dir_path)
    if not stores:
        return file_handling.get_dir_filemap(dir_path, time_regex, point_regex)

    rows = []
    for store in stores:
        try:
            rows.extend(_store_rows(store, time_regex, point_regex, only_written))
        except ValueError as e:
            logging.warning(f"Skipping {_store_name(store)}: {e}")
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


def _input_store_info(input_ref):
    # Per-axis scale and unit of the input store, to carry pixel size and time
    # step over, and its positions labels (per-Time stores).
    try:
        root, _, axes = _open_image_array(parse_ref(input_ref)[0])
        positions = root.attrs.get(POSITIONS_ATTR)
        multiscale = root.attrs["ome"]["multiscales"][0]
        units = {a["name"]: a.get("unit") for a in multiscale["axes"]}
        for transform in multiscale["datasets"][0]["coordinateTransformations"]:
            if transform.get("type") == "scale":
                return dict(zip(axes, transform["scale"])), units, positions
        return {}, units, positions
    except Exception:
        return {}, {}, None


def _create_store(store, n_frames, frame_shape, dtype, axes, padded, input_ref, lead):
    scales, units, positions = _input_store_info(input_ref)
    store_axes = [lead, *axes]
    shape = (n_frames, *frame_shape)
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
            shape=(n_frames, 2),
            chunks=(1, 2),
            dtype="int32",
            fill_value=0,
        )
    # p (positions) is not an OME axis type, so it is left untyped.
    axis_types = {"t": "time", "c": "channel", "p": None}
    ome_axes = []
    for axis in store_axes:
        entry = {"name": axis}
        axis_type = axis_types.get(axis, "space")
        if axis_type:
            entry["type"] = axis_type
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
    # Positions identify the Point of each frame of a per-Time store.
    if lead == "p" and positions is not None:
        root.attrs[POSITIONS_ATTR] = positions


def _grow_store(store, n_frames):
    root, arr, _ = _open_image_array(store, mode="r+")
    if arr.shape[0] < n_frames:
        arr.resize((n_frames, *arr.shape[1:]))
        shapes = _frame_shapes(root)
        if shapes is not None:
            shapes.resize((n_frames, 2))


def create_output_stores(
    input_refs, output_refs, frame_shape, dtype, axes, padded=False
):
    """Create the zarr stores the output_refs point to, before any parallel
    write. frame_shape/axes describe one frame in TIFF layout (axes e.g.
    "yx", "cyx", "zyx", "zcyx"); for a padded store frame_shape ends with the
    YX canvas. Each store gets the leading axis (t or p) of its references and
    as many frames as its input store. Existing stores are kept (and grown if
    the input gained frames), so that a partial run resumes. Does nothing for
    TIFF outputs."""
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
        store, lead, index = parse_ref_axis(out_ref)
        count = index + 1
        if is_zarr_ref(input_ref):
            count = max(count, n_frames(parse_ref(input_ref)[0]))
        previous = stores.get(store, (0, input_ref, lead))
        stores[store] = (max(previous[0], count), previous[1], lead)

    for store, (count, input_ref, lead) in stores.items():
        if os.path.isdir(store):
            _, arr, existing_axes = _open_image_array(store)
            if (
                tuple(arr.shape[1:]) != ome_shape
                or existing_axes != [lead, *ome_axes]
                or arr.dtype != np.dtype(dtype)
            ):
                raise ValueError(
                    f"Existing store {store} has frame shape {arr.shape[1:]} "
                    f"({existing_axes}, {arr.dtype}) but {ome_shape} "
                    f"({[lead, *ome_axes]}, {np.dtype(dtype)}) is needed. "
                    "Delete it to recreate it."
                )
            _grow_store(store, count)
        else:
            os.makedirs(os.path.dirname(store), exist_ok=True)
            _create_store(
                store, count, ome_shape, dtype, ome_axes, padded, input_ref, lead
            )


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
