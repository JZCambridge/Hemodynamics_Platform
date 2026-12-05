# -*- coding: utf-8 -*-
"""Prepare coronary DICOM studies for HEDYS, without depending on its GUI.

Examples (activate the hymo environment first)::

    python BatchDCMDataPrepareMain.py prepare --input-folder E:\\ZJ --output-folder E:\\ZJ_process

Preparation uses SimpleITK/GDCM, calibrated HU and physical DICOM geometry.
See https://simpleitk.readthedocs.io/en/master/link_DicomSeriesReader_docs.html
and DICOM PS3.3 C.7.6.2 / C.8.2. LPS/int16 is the existing executable's
compatibility profile, not a universal requirement for CT research.
Mask generation is a separate, user-controlled step in Batch Preprocessing.
"""

import argparse
import csv
import hashlib
import json
import operator
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime


DEFAULT_INPUT_FOLDER = r"E:\ZJ"
DEFAULT_OUTPUT_FOLDER = r"E:\ZJ_process"
DEFAULT_CASES_PER_BATCH = 100
DEFAULT_PARALLEL_WORKERS = 24
MAX_PARALLEL_WORKERS = 24
_GDCM_LOCK = threading.Lock()
_ITK_THREAD_LOCK = threading.Lock()
_ITK_THREAD_USERS = 0
_ITK_PREVIOUS_THREADS = None
OUTPUT_FOLDER_NAME = "0_Initial_Segmentation"
MANIFEST_FILE_NAME = "BatchDCMDataPrepare_manifest.csv"
CANDIDATES_FILE_NAME = "BatchDCMDataPrepare_candidates.csv"
CTA_RELATIVE_PATH = Path("Preproc") / "OriData" / "CTA.nii.gz"
GEOMETRY_TOLERANCE_MM = 0.01
MANIFEST_FIELDS = (
    "rank", "case_id", "source_case_name", "source_path", "source_relative_path",
    "batch_index", "batch_name", "batch_position", "cases_per_batch", "case_relative_path",
    "preparation_status", "preparation_error", "selection_warning", "observed_patient_ids",
    "observed_protocols", "character_set",
    "patient_id", "patient_name", "study_uid", "series_uid", "series_description",
    "protocol", "slice_count", "image_size", "spacing", "origin", "direction", "hu_min", "hu_max",
    "source_dicom_sha256", "prepared_cta_sha256", "prepared_at", "software_versions",
    "ready_for_mask_generation",
)
CANDIDATE_FIELDS = (
    "case_id", "source_relative_path", "patient_id", "patient_name", "study_uid", "series_uid",
    "study_date", "study_time", "description", "protocol", "series_number", "slice_count",
    "spacing_z", "coverage_mm", "eligible", "reason", "selected",
    "character_set",
)
TAGS = {
    "sop_class": "0008|0016", "sop_uid": "0008|0018", "image_type": "0008|0008",
    "modality": "0008|0060", "description": "0008|103e", "protocol": "0018|1030",
    "contrast": "0018|0010", "patient_id": "0010|0020", "patient_name": "0010|0010",
    "study_uid": "0020|000d", "series_uid": "0020|000e", "series_number": "0020|0011",
    "study_date": "0008|0020", "study_time": "0008|0030", "position": "0020|0032",
    "orientation": "0020|0037", "pixel_spacing": "0028|0030", "rows": "0028|0010",
    "columns": "0028|0011", "samples": "0028|0002", "frames": "0028|0008",
    "rescale_type": "0028|1054", "slope": "0028|1053", "intercept": "0028|1052",
    "character_set": "0008|0005",
}
# DICOM PS3.18 Table D-1 maps these declarations to standard Python codecs.
DICOM_TEXT_CODECS = {
    "": "ascii", "ISO_IR 6": "ascii", "ISO_IR 192": "utf-8",
    "GB18030": "gb18030", "GBK": "gbk", "ISO_IR 100": "iso8859-1",
    "ISO_IR 101": "iso8859-2", "ISO_IR 109": "iso8859-3", "ISO_IR 110": "iso8859-4",
    "ISO_IR 144": "iso8859-5", "ISO_IR 127": "iso8859-6", "ISO_IR 126": "iso8859-7",
    "ISO_IR 138": "iso8859-8", "ISO_IR 148": "iso8859-9", "ISO_IR 203": "iso8859-15",
    "ISO_IR 166": "tis-620", "ISO_IR 13": "shift_jis",
    "ISO 2022 IR 13\\ISO 2022 IR 87": "iso2022_jp",
    "ISO 2022 IR 6\\ISO 2022 IR 149": "iso2022_kr",
}


class PreparationError(ValueError):
    def __init__(self, message, status="invalid_dicom"):
        super().__init__(message)
        self.status = status


def _imaging():
    import numpy as np
    import SimpleITK as sitk
    return np, sitk


def _format_duration(seconds):
    if seconds is None:
        return "estimating..."
    seconds = max(0, int(seconds + 0.5))
    return "{0:02d}:{1:02d}:{2:02d}".format(seconds // 3600, seconds // 60 % 60, seconds % 60)


def _progress_timing(started, processed, total, now=None):
    elapsed = max(0.0, (time.monotonic() if now is None else now) - started)
    rate = processed / elapsed if elapsed > 0 and processed else 0.0
    remaining = max(0, total - processed)
    eta = remaining / rate if rate else None
    if total and not remaining:
        eta = 0.0
    return {"elapsed_seconds": elapsed, "eta_seconds": eta, "cases_per_second": rate}


def _available_memory_bytes():
    """Use native OS information; standalone preparation needs no psutil."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                    (name, ctypes.c_ulonglong) for name in (
                        "total_phys", "avail_phys", "total_page", "avail_page",
                        "total_virtual", "avail_virtual", "avail_extended")]
            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.avail_phys)
        else:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, AttributeError):
        pass
    return 8 * 1024 ** 3


class _ConversionBudget:
    """Bound in-memory conversions while allowing lightweight case work ahead."""
    def __init__(self, capacity_bytes):
        self.capacity = max(1, int(capacity_bytes))
        self.used = 0
        self.condition = threading.Condition()

    @contextmanager
    def reserve(self, required_bytes):
        reservation = min(self.capacity, max(1, int(required_bytes)))
        with self.condition:
            while self.used + reservation > self.capacity:
                self.condition.wait()
            self.used += reservation
        try:
            yield
        finally:
            with self.condition:
                self.used -= reservation
                self.condition.notify_all()


@contextmanager
def _single_itk_thread():
    global _ITK_THREAD_USERS, _ITK_PREVIOUS_THREADS
    _, sitk = _imaging()
    with _ITK_THREAD_LOCK:
        if not _ITK_THREAD_USERS:
            _ITK_PREVIOUS_THREADS = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        _ITK_THREAD_USERS += 1
    try:
        yield
    finally:
        with _ITK_THREAD_LOCK:
            _ITK_THREAD_USERS -= 1
            if not _ITK_THREAD_USERS:
                sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(_ITK_PREVIOUS_THREADS)


def _initial_root(output_folder):
    path = Path(output_folder).expanduser().resolve()
    return path if path.name.casefold() == OUTPUT_FOLDER_NAME.casefold() else path / OUTPUT_FOLDER_NAME


def _short_error(error):
    text = str(error).encode("utf-8", "backslashreplace").decode("utf-8")
    return " ".join(text.replace("\x00", "").split())[:2000]


def _decode_dicom_value(value, character_set):
    """Decode GDCM's raw metadata bytes using the declared DICOM encoding.

    SimpleITK 2.0 exposes non-UTF8 bytes with surrogateescape. Reconstructing
    those bytes also handles legacy byte pairs that happen to be valid UTF8.
    Unsupported/malformed text is escaped, never guessed or silently dropped.
    """
    raw = value.encode("utf-8", "surrogateescape")
    if raw.isascii() and b"\x1b" not in raw:
        return value, ""
    declaration = character_set.strip().upper()
    codec = DICOM_TEXT_CODECS.get(declaration)
    try:
        if codec is None:
            raise LookupError("Unsupported DICOM character set")
        return raw.decode(codec), ""
    except (UnicodeError, LookupError):
        escaped = "".join(chr(byte) if 32 <= byte < 127 else "\\x{0:02x}".format(byte) for byte in raw)
        return escaped, "Unresolved text encoding: " + (declaration or "missing SpecificCharacterSet")


def _is_dicom_file(path):
    if path.suffix.lower() in (".dcm", ".ima"):
        return True
    if path.name.upper() == "DICOMDIR":
        return False
    try:
        with path.open("rb") as stream:
            stream.seek(128)
            return stream.read(4) == b"DICM"
    except OSError:
        return False


def _dicom_directories(root):
    for current, dirs, files in os.walk(str(root)):
        dirs.sort(key=str.casefold)
        paths = [Path(current) / name for name in sorted(files, key=str.casefold)]
        dicoms = [path for path in paths if _is_dicom_file(path)]
        if dicoms:
            yield Path(current), dicoms


def discover_patient_folders(input_folder):
    """Discover patient/study/files layout, with optional grouping containers.

    Empty patient siblings are retained. Nonempty ancillary directories are
    ignored. This intentionally does not infer case boundaries from names.
    """
    root = Path(input_folder).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    patients = {directory.parent for directory, _ in _dicom_directories(root)}
    if root in patients or any(root not in p.parents for p in patients):
        raise ValueError("Expected input/group/patient/study/DICOM or input/patient/study/DICOM layout.")
    containers = {path.parent for path in patients}
    for container in containers:
        for child in container.iterdir():
            if (child.is_dir() and not any(child.iterdir())
                    and not any(child == p or child in p.parents for p in patients)):
                patients.add(child)
    names = {}
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update("{0}{1}".format(prefix, i) for prefix in ("COM", "LPT") for i in range(1, 10))
    for path in patients:
        name = path.name
        if (re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith((" ", "."))
                or name.split(".")[0].upper() in reserved):
            raise ValueError("Unsafe case folder name: {0}".format(name))
        key = name.casefold()
        if key in names:
            raise ValueError("Duplicate case name: {0} and {1}".format(names[key], path))
        names[key] = path
    return sorted(patients, key=lambda p: p.relative_to(root).as_posix().casefold())


def _read_header(path):
    with _GDCM_LOCK:
        _, sitk = _imaging()
        reader = sitk.ImageFileReader()
        reader.SetImageIO("GDCMImageIO")
        reader.SetFileName(str(path))
        reader.ReadImageInformation()
        values = {name: reader.GetMetaData(tag).strip(" \x00")
                  if reader.HasMetaDataKey(tag) else "" for name, tag in TAGS.items()}
        warnings = set()
        for name in ("description", "protocol", "contrast", "patient_id", "patient_name"):
            values[name], warning = _decode_dicom_value(values[name], values["character_set"])
            if warning:
                warnings.add(warning)
        values["metadata_encoding_warning"] = "; ".join(sorted(warnings))
        values["path"] = str(path)
        del reader
        return values

def _numbers(value, count, label):
    np, _ = _imaging()
    try:
        result = np.asarray([float(v) for v in value.split("\\")], dtype=float)
    except (ValueError, AttributeError):
        raise PreparationError("Invalid {0}".format(label))
    if result.size != count or not np.isfinite(result).all():
        raise PreparationError("Missing or invalid {0}".format(label))
    return result


def _ordered_headers(headers):
    """Validate and sort a single-frame series by dot(IPP, row cross column)."""
    np, _ = _imaging()
    if len(headers) < 2:
        raise PreparationError("A 3-D series requires at least two slices.")
    first = headers[0]
    ids = {h["patient_id"] for h in headers if h["patient_id"]}
    if len(ids) > 1:
        raise PreparationError("Different PatientIDs within the selected series.", "identity_conflict")
    for key in ("study_uid", "series_uid", "rows", "columns", "samples", "image_type", "modality"):
        if len({h[key] for h in headers}) != 1:
            raise PreparationError("Inconsistent {0} within series.".format(key))
    orientation = _numbers(first["orientation"], 6, "ImageOrientationPatient")
    row, column = orientation[:3], orientation[3:]
    if (abs(np.linalg.norm(row) - 1) > 1e-4 or abs(np.linalg.norm(column) - 1) > 1e-4
            or abs(np.dot(row, column)) > 1e-4):
        raise PreparationError("Non-orthonormal slice orientation.")
    normal = np.cross(row, column)
    pixel_spacing = _numbers(first["pixel_spacing"], 2, "PixelSpacing")
    if (pixel_spacing <= 0).any():
        raise PreparationError("Pixel spacing must be positive.")
    seen_sops = set()
    positions = []
    for header in headers:
        try:
            slope, intercept = float(header["slope"]), float(header["intercept"])
        except (ValueError, TypeError):
            raise PreparationError("Missing or invalid CT rescale slope/intercept.")
        if not np.isfinite([slope, intercept]).all() or slope == 0:
            raise PreparationError("Invalid CT rescale slope/intercept.")
        if header["rescale_type"] and header["rescale_type"].upper() != "HU":
            raise PreparationError("Mixed or non-HU CT calibration units.")
        if int(header["frames"] or "1") != 1:
            raise PreparationError("Enhanced/multiframe CT needs explicit frame extraction; not silently flattened.")
        if header["sop_uid"] in seen_sops or not header["sop_uid"]:
            raise PreparationError("Missing or duplicate SOPInstanceUID.")
        seen_sops.add(header["sop_uid"])
        if not np.allclose(_numbers(header["orientation"], 6, "orientation"), orientation, rtol=0, atol=1e-4):
            raise PreparationError("Changing orientation within series.")
        if not np.allclose(_numbers(header["pixel_spacing"], 2, "PixelSpacing"), pixel_spacing, rtol=0, atol=1e-5):
            raise PreparationError("Changing in-plane spacing within series.")
        position = _numbers(header["position"], 3, "ImagePositionPatient")
        positions.append((float(np.dot(position, normal)), position, header))
    positions.sort(key=lambda item: item[0])
    projected = np.asarray([item[0] for item in positions])
    gaps = np.diff(projected)
    step = float(np.median(gaps))
    if (gaps <= GEOMETRY_TOLERANCE_MM).any():
        raise PreparationError("Duplicate spatial slice positions or mixed phases.")
    tolerance = max(GEOMETRY_TOLERANCE_MM, step * 0.01)
    if not np.allclose(gaps, step, rtol=0, atol=tolerance):
        raise PreparationError("Missing slices or nonuniform slice spacing.")
    start = positions[0][1]
    for distance, position, _ in positions:
        expected = start + normal * (distance - projected[0])
        if np.linalg.norm(position - expected) > GEOMETRY_TOLERANCE_MM:
            raise PreparationError("Sheared/tilted slice geometry requires explicit correction.")
    return [item[2] for item in positions], step, float(projected[-1] - projected[0])


def inspect_patient_series(patient_path):
    """Read headers only; keep phases/studies separate and report candidate QA."""
    _, sitk = _imaging()
    groups = {}
    ignored_nonimage = 0
    for directory, discovered in _dicom_directories(Path(patient_path)):
        # GDCM excludes non-image objects (e.g. ECG waveforms/presentation states).
        # Sending those objects to ImageFileReader would reject an otherwise valid CTA.
        with _GDCM_LOCK:
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory)) or []
            files = sorted({str(path) for uid in series_ids for path in
                            sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), uid)})
        ignored_nonimage += max(0, len(discovered) - len(files))
        if not files:
            raise PreparationError("DICOM folder contains no readable image series: " + directory.name)
        for path in files:
            path = Path(path)
            try:
                header = _read_header(path)
            except Exception as error:
                raise PreparationError("Unreadable DICOM {0}: {1}".format(path.name, _short_error(error)))
            if not header["study_uid"] or not header["series_uid"]:
                raise PreparationError("DICOM is missing study/series UID: {0}".format(path.name))
            key = (header["study_uid"], header["series_uid"])
            groups.setdefault(key, []).append(header)
    candidates = []
    for key in sorted(groups):
        headers = groups[key]
        first = headers[0]
        candidate = {name: first[name] for name in (
            "series_uid", "study_uid", "patient_id", "patient_name", "description", "protocol",
            "study_date", "study_time", "series_number", "character_set")}
        text = " ".join((first["description"], first["protocol"])).lower()
        types = first["image_type"].upper().split("\\")
        cardiac = bool(re.search(r"coron|cardi[ao]|corcta|冠脉|冠状动脉", text))
        candidate.update(files=[h["path"] for h in headers], _headers=headers,
                         eligible=False, reason="", cardiac_evidence=cardiac,
                         ignored_nonimage_files=ignored_nonimage,
                         slice_count=len(headers), spacing_z="", coverage_mm="",
                         phase_rank=0 if "bestdiast" in text else 1 if "bestsyst" in text else 2)
        reasons = []
        if first["modality"].upper() != "CT" or first["samples"] != "1":
            reasons.append("not scalar CT")
        if "ORIGINAL" not in types or any(t in types for t in ("DERIVED", "LOCALIZER")):
            reasons.append("not original axial acquisition")
        if not cardiac:
            reasons.append("no coronary/cardiac protocol evidence")
        if not first["contrast"]:
            reasons.append("no contrast-agent metadata")
        if re.search(r"casc|calcium|钙化积分|localiz|scout|topogram|\b(?:cpr|mpr|vrt|mip)\b", text):
            reasons.append("scout, calcium scoring or derived reconstruction")
        if first["rescale_type"] and first["rescale_type"].upper() != "HU":
            reasons.append("calibration units are not HU")
        if not reasons:
            try:
                ordered, step, coverage = _ordered_headers(headers)
                candidate.update(files=[h["path"] for h in ordered], _headers=ordered,
                                 spacing_z=step, coverage_mm=coverage, eligible=True)
            except PreparationError as error:
                reasons.append(str(error))
        candidate["reason"] = "; ".join(reasons)
        candidates.append(candidate)
    return candidates


def select_series(candidates, override_uid=None):
    if override_uid:
        selected = [c for c in candidates if c["series_uid"] == override_uid]
        if len(selected) != 1:
            raise PreparationError("Override series UID is missing or ambiguous.", "no_eligible_series")
        if not selected[0]["eligible"]:
            raise PreparationError("Override series rejected: " + selected[0]["reason"])
        return selected[0]
    identities = {h["patient_id"] for c in candidates for h in c["_headers"] if h["patient_id"]}
    if len(identities) > 1:
        raise PreparationError("Different PatientIDs across studies; select a series explicitly.", "identity_conflict")
    eligible = [c for c in candidates if c["eligible"]]
    if not eligible:
        raise PreparationError("No eligible coronary CTA series; see candidate table.", "no_eligible_series")
    latest = max((c["study_date"], c["study_time"], c["study_uid"]) for c in eligible)
    eligible = [c for c in eligible if (c["study_date"], c["study_time"], c["study_uid"]) == latest]
    def order(c):
        try:
            number = int(c["series_number"])
        except ValueError:
            number = sys.maxsize
        return (c["phase_rank"], c["spacing_z"], -c["coverage_mm"], number, c["series_uid"])
    return min(eligible, key=order)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_fingerprint(candidate):
    digest = hashlib.sha256()
    for path in candidate["files"]:
        digest.update(bytes.fromhex(_sha256_file(path)))
    return digest.hexdigest()


def _same_grid(a, b):
    np, _ = _imaging()
    return (a.GetDimension() == b.GetDimension() and a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=0, atol=1e-5)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=1e-3)
            and np.allclose(a.GetDirection(), b.GetDirection(), rtol=0, atol=1e-5))


def convert_series(candidate, destination):
    """Publish a verified, lossless LPS/int16 volume. Never resample slices."""
    np, sitk = _imaging()
    headers = candidate.get("_headers") or [_read_header(p) for p in candidate["files"]]
    ordered, step, _ = _ordered_headers(headers)
    files = [h["path"] for h in ordered]
    with _GDCM_LOCK:
        reader = sitk.ImageSeriesReader()
        reader.SetImageIO("GDCMImageIO")
        reader.SetFileNames(files)
        reader.SetOutputPixelType(sitk.sitkFloat64)  # Do not truncate fractional rescale slopes.
        source = reader.Execute()
        del reader
    if source.GetDimension() != 3 or source.GetNumberOfComponentsPerPixel() != 1:
        raise PreparationError("Expected a scalar 3-D image.")
    if source.GetSize()[2] != len(files) or abs(source.GetSpacing()[2] - step) > GEOMETRY_TOLERANCE_MM:
        raise PreparationError("Reader slice count/spacing disagrees with DICOM geometry.")
    image = sitk.DICOMOrient(source, "LPS")
    del source
    values = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(values).all():
        raise PreparationError("Nonfinite decoded HU values.")
    if not np.equal(values, np.rint(values)).all():
        raise PreparationError("Fractional decoded HU cannot be saved losslessly as int16.")
    low, high = float(values.min()), float(values.max())
    if low < -32768 or high > 32767:
        raise PreparationError("Decoded HU is outside signed-int16 range.")
    prepared = sitk.Cast(image, sitk.sitkInt16)
    del values, image
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dcm_prepare_", dir=str(destination.parent)) as temporary:
        temporary_path = Path(temporary) / "CTA.nii.gz"
        sitk.WriteImage(prepared, str(temporary_path), True)
        reread = sitk.ReadImage(str(temporary_path))
        if (not _same_grid(prepared, reread) or reread.GetPixelID() != sitk.sitkInt16
                or not np.array_equal(sitk.GetArrayViewFromImage(prepared), sitk.GetArrayViewFromImage(reread))):
            raise PreparationError("NIfTI round-trip values or geometry changed.")
        digest = _sha256_file(temporary_path)
        os.replace(str(temporary_path), str(destination))
        if _sha256_file(destination) != digest:
            raise IOError("Published CTA checksum mismatch.")
    return {
        "image_size": json.dumps(prepared.GetSize()), "spacing": json.dumps(prepared.GetSpacing()),
        "origin": json.dumps(prepared.GetOrigin()), "direction": json.dumps(prepared.GetDirection()),
        "hu_min": low, "hu_max": high, "prepared_cta_sha256": digest,
        "software_versions": "Python {0}; SimpleITK {1}; numpy {2}".format(
            sys.version.split()[0], sitk.Version_VersionString(), np.__version__),
    }


@contextmanager
def _output_lock(initial_root):
    """One preparation writer per output; OS releases lock on exit."""
    root = Path(initial_root)
    root.mkdir(parents=True, exist_ok=True)
    stream = (root / "BatchDCMDataPrepare.lock").open("a+b")
    acquired = False
    try:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError:
            raise RuntimeError("Another DCM preparation process is using this output.")
        yield
    finally:
        if acquired:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _read_csv(path):
    if not Path(path).is_file():
        return []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path, rows, base_fields, encoding="utf-8-sig"):
    path = Path(path)
    fields = list(base_fields)
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix="." + path.name, suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding=encoding, errors="backslashreplace", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _overrides(value):
    if not value:
        return {}
    if isinstance(value, dict):
        return {str(k).replace("\\", "/").casefold(): str(v).strip() for k, v in value.items()}
    result = {}
    for row in _read_csv(value):
        key = (row.get("source_relative_path") or row.get("case_id") or "").replace("\\", "/").casefold()
        uid = (row.get("series_uid") or "").strip()
        if not key or not uid or key in result:
            raise ValueError("Overrides require unique source_relative_path (or case_id) and series_uid.")
        result[key] = uid
    if not result:
        raise ValueError("No series overrides were found in {0}".format(value))
    return result


def _invalidate_case_records(initial, row):
    """Discard completion claims only, preserving files for the runner's backups."""
    record_path = initial / row["batch_name"] / "Table" / "seg_record" / "batch_seg.csv"
    records = _read_csv(record_path)
    for record in records:
        if record.get("case_id", "").casefold() == row["case_id"].casefold():
            for key in list(record):
                if key.startswith(("run_", "complete_")) or key.endswith("_failed"):
                    record[key] = 0
                elif key.endswith(("_er_msg", "_sha256")):
                    record[key] = ""
    if records:
        # Legacy ledger readers use utf-8, not utf-8-sig; do not add a BOM.
        _write_csv(record_path, records, tuple(records[0]), encoding="utf-8")
    for key in list(row):
        if key.startswith(("run_", "complete_")) or key.endswith("_failed"):
            row[key] = 0
        elif key.endswith("_er_msg"):
            row[key] = ""
    if "qa_status" in row:
        row["qa_status"] = "NOT_RUN"
        row["qa_error"] = ""
    row["ready_for_mask_generation"] = 0


def _prepare_one_case(patient, row, initial, overrides, known_cases, reprepare_changed,
                      commit_lock, conversion_budget, available_memory):
    """Own one case; return metadata for the coordinator's single CSV writer."""
    row = dict(row)
    case_path = initial / row["case_relative_path"]
    destination = case_path / CTA_RELATIVE_PATH
    marker = case_path / "0.dcm"
    candidates = []
    selected_series = None
    try:
        candidates = inspect_patient_series(patient)
        row["observed_patient_ids"] = json.dumps(sorted({h["patient_id"] for c in candidates
            for h in c["_headers"] if h["patient_id"]}), ensure_ascii=False)
        row["observed_protocols"] = "; ".join(sorted({c["protocol"] for c in candidates if c["protocol"]}))
        if not candidates:
            raise PreparationError("No DICOM files found.", "empty")
        override = overrides.get(row["source_relative_path"].casefold(), overrides.get(patient.name.casefold()))
        selected_series = select_series(candidates, override)
        fingerprint = _source_fingerprint(selected_series)
        unchanged = (row.get("source_dicom_sha256") == fingerprint
                     and row.get("series_uid") == selected_series["series_uid"]
                     and destination.is_file()
                     and row.get("prepared_cta_sha256") == _sha256_file(destination))
        # Recover a crash between CTA publication and its CSV checkpoint.
        recover_pending = (patient.name.casefold() in known_cases
                           and row.get("preparation_status") == "pending"
                           and not row.get("prepared_cta_sha256"))
        if not unchanged and destination.exists():
            if not row.get("prepared_cta_sha256") and not recover_pending:
                raise PreparationError("Existing CTA is not owned by this manifest; choose a fresh output.")
            if not reprepare_changed and not recover_pending:
                raise PreparationError("CTA or selected source changed; enable explicit re-preparation.", "change_requires_reprepare")
        if marker.exists() and marker.stat().st_size:
            raise PreparationError("Refusing to overwrite a nonempty 0.dcm.")
        if not unchanged:
            # Conversion first writes into a private staging directory.
            case_path.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".prepare_", dir=str(case_path)) as temporary:
                staged = Path(temporary) / "CTA.nii.gz"
                header = selected_series["_headers"][0]
                voxels = int(header["rows"]) * int(header["columns"]) * len(selected_series["files"])
                required_memory = voxels * 32 + 64 * 1024 ** 2
                if required_memory > available_memory:
                    raise PreparationError("Estimated conversion memory exceeds available RAM.")
                with conversion_budget.reserve(required_memory):
                    audit = convert_series(selected_series, staged)
                if _source_fingerprint(selected_series) != fingerprint:
                    raise PreparationError("Source DICOM changed during conversion.")
                if recover_pending and destination.is_file() and _sha256_file(destination) != audit["prepared_cta_sha256"]:
                    raise PreparationError("Uncheckpointed CTA does not match the verified source; choose a fresh output.")
                with commit_lock:
                    if destination.is_file():
                        backup = destination.with_name("CTA.previous.{0}.nii.gz".format(time.time_ns()))
                        shutil.copy2(str(destination), str(backup))
                        row.update(previous_series_uid=row.get("series_uid", ""),
                                   previous_cta_sha256=row.get("prepared_cta_sha256", ""),
                                   previous_cta_path=str(backup))
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    _invalidate_case_records(initial, row)
                    os.replace(str(staged), str(destination))
                    row.update(audit)
        for key in ("patient_id", "patient_name", "study_uid", "series_uid", "protocol", "slice_count", "character_set"):
            row[key] = selected_series[key]
        row["series_description"] = selected_series["description"]
        row["source_dicom_sha256"] = fingerprint
        warnings = []
        if len({c["study_uid"] for c in candidates if c["eligible"]}) > 1:
            warnings.append("multiple coronary studies; latest selected")
        if selected_series["phase_rank"] == 2:
            warnings.append("no preferred phase label on selected series")
        if not selected_series["study_date"]:
            warnings.append("StudyDate missing; deterministic UID fallback")
        if override:
            warnings.append("explicit series override")
        if selected_series.get("ignored_nonimage_files"):
            warnings.append("GDCM excluded {0} non-image objects".format(selected_series["ignored_nonimage_files"]))
        warnings.extend(sorted({h["metadata_encoding_warning"] for c in candidates
                                for h in c["_headers"] if h["metadata_encoding_warning"]}))
        row["selection_warning"] = "; ".join(warnings)
        marker.touch(exist_ok=True)
        row["preparation_status"] = "unchanged" if unchanged else "prepared"
        row["preparation_error"] = ""
        row["ready_for_mask_generation"] = 1
        row["prepared_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    except Exception as error:
        status = getattr(error, "status", "failed")
        row["preparation_status"] = status
        row["preparation_error"] = _short_error(error)
        row["ready_for_mask_generation"] = 0
        if "qa_status" in row:
            row["qa_status"] = "NOT_RUN"
            row["qa_error"] = ""
        # Failed or blocked input must not be rediscovered by BatchCoronary.
        if marker.is_file() and marker.stat().st_size == 0:
            marker.unlink()

    cardiac = [c for c in candidates if c["cardiac_evidence"]]
    reported = cardiac or sorted(candidates, key=lambda c: -c["slice_count"])[:3]
    entries = []
    for candidate in reported:
        entry = {key: candidate.get(key, "") for key in CANDIDATE_FIELDS}
        entry.update(case_id=patient.name, source_relative_path=row["source_relative_path"],
                     selected=int(candidate is selected_series))
        entries.append(entry)
    return {"row": row, "candidates": entries}


def prepare_batch_data(input_folder=DEFAULT_INPUT_FOLDER, output_folder=DEFAULT_OUTPUT_FOLDER,
                       cases_per_batch=100, case_limit=0, series_overrides=None, selected_cases=None,
                       reprepare_changed=False, progress_callback=None,
                       parallel_workers=DEFAULT_PARALLEL_WORKERS):
    """Prepare independent cases; serialize checkpoints and preserve source order."""
    started = time.monotonic()
    try:
        workers = operator.index(parallel_workers)
    except TypeError:
        raise ValueError("Parallel workers must be an integer from 1 to 24.")
    if isinstance(parallel_workers, bool) or not 1 <= workers <= MAX_PARALLEL_WORKERS:
        raise ValueError("Parallel workers must be an integer from 1 to 24.")
    source = Path(input_folder).expanduser().resolve()
    initial = _initial_root(output_folder)
    output = initial.parent
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Input and output folders must be disjoint.")
    if not 1 <= int(cases_per_batch) <= 100 or int(case_limit) < 0:
        raise ValueError("Batch size must be 1..100; case limit must be nonnegative.")
    patients = discover_patient_folders(source)
    if not patients:
        raise ValueError("No patient/study/DICOM folders found.")
    overrides = _overrides(series_overrides)
    wanted = {str(v).replace("\\", "/").casefold() for v in selected_cases} if selected_cases else None
    selected = [p for p in patients if wanted is None or p.name.casefold() in wanted
                or p.relative_to(source).as_posix().casefold() in wanted]
    if wanted:
        matched = {k for k in wanted if any(k == p.name.casefold() or
                   k == p.relative_to(source).as_posix().casefold() for p in selected)}
        if matched != wanted:
            raise ValueError("Unknown selected cases: " + ", ".join(sorted(wanted - matched)))
    if case_limit:
        selected = selected[:int(case_limit)]
    known_keys = {p.name.casefold() for p in patients} | {p.relative_to(source).as_posix().casefold() for p in patients}
    if set(overrides) - known_keys:
        raise ValueError("Override case was not found: " + ", ".join(sorted(set(overrides) - known_keys)))
    with _output_lock(initial):
        manifest_path = initial / MANIFEST_FILE_NAME
        rows = _read_csv(manifest_path)
        by_name = {row["case_id"].casefold(): row for row in rows}
        known_cases = set(by_name)
        next_rank = max([int(row["rank"]) for row in rows] or [0]) + 1
        # Establish the full source order even for a representative smoke subset.
        original_ranks = {p: i + 1 for i, p in enumerate(patients)}
        for patient in selected:
            relative = patient.relative_to(source).as_posix()
            old = by_name.get(patient.name.casefold())
            if old:
                if old["source_relative_path"] != relative or int(old["cases_per_batch"]) != int(cases_per_batch):
                    raise ValueError("Existing case source/batch assignment changed: " + patient.name)
                old["source_path"] = str(patient)
                continue
            rank = original_ranks[patient] if not rows else max(next_rank, original_ranks[patient])
            next_rank = rank + 1
            index = (rank - 1) // int(cases_per_batch)
            batch = "batch_{0}".format(index)
            row = dict.fromkeys(MANIFEST_FIELDS, "")
            row.update(rank=rank, case_id=patient.name, source_case_name=patient.name,
                       source_path=str(patient), source_relative_path=relative, batch_index=index,
                       batch_name=batch, batch_position=(rank - 1) % int(cases_per_batch) + 1,
                       cases_per_batch=cases_per_batch, case_relative_path=batch + "/" + patient.name,
                       preparation_status="pending", ready_for_mask_generation=0)
            rows.append(row)
            by_name[patient.name.casefold()] = row
        rows.sort(key=lambda row: int(row["rank"]))
        _write_csv(manifest_path, rows, MANIFEST_FIELDS)
        catalog_path = initial / CANDIDATES_FILE_NAME
        catalog = _read_csv(catalog_path)
        counts = {"total": len(selected), "processed": 0, "prepared": 0, "unchanged": 0,
                  "failed": 0, "empty": 0, "identity_conflict": 0}
        commit_lock = threading.Lock()
        available_memory = _available_memory_bytes()
        conversion_budget = _ConversionBudget(available_memory // 2)
        effective_workers = min(workers, max(1, len(selected)))

        def event(case_id="", status="starting", message=""):
            update = dict(counts, case_id=case_id, status=status, message=message,
                          parallel_workers=workers, effective_workers=effective_workers,
                          conversion_memory_budget_bytes=conversion_budget.capacity)
            update.update(_progress_timing(started, counts["processed"], counts["total"]))
            if counts["processed"] < min(4, effective_workers):
                update["eta_seconds"] = None
            return update

        def emit(update):
            if progress_callback:
                progress_callback(update)

        def prepare_one(patient):
            return _prepare_one_case(
                patient, by_name[patient.name.casefold()], initial, overrides, known_cases,
                reprepare_changed, commit_lock, conversion_budget, available_memory)

        def checkpoint(outcome):
            row = outcome["row"]
            stored = by_name[row["case_id"].casefold()]
            stored.clear()
            stored.update(row)
            catalog[:] = [c for c in catalog if c.get("case_id") != row["case_id"]]
            catalog.extend(outcome["candidates"])
            # Completion order never changes manifest or candidate presentation order.
            catalog.sort(key=lambda c: (int(by_name[c["case_id"].casefold()]["rank"]), c["series_uid"]))
            _write_csv(catalog_path, catalog, CANDIDATE_FIELDS)
            _write_csv(manifest_path, rows, MANIFEST_FIELDS)
            status = row["preparation_status"]
            key = status if status in ("prepared", "unchanged", "empty", "identity_conflict") else "failed"
            counts[key] += 1
            counts["processed"] += 1
            return event(row["case_id"], status, row["preparation_error"])

        def hide_uncheckpointed(outcome):
            # A failed CSV write must not expose an unrecorded new CTA downstream.
            row = outcome["row"]
            if row["preparation_status"] == "prepared":
                marker = initial / row["case_relative_path"] / "0.dcm"
                if marker.is_file() and marker.stat().st_size == 0:
                    marker.unlink()

        emit(event())
        with _single_itk_thread():
            if effective_workers == 1:
                for patient in selected:
                    emit(checkpoint(prepare_one(patient)))
            else:
                patients_left = iter(selected)
                pending = {}
                stop_error = fatal_error = None
                with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="DCM-prepare") as executor:
                    def fill_workers():
                        while len(pending) < effective_workers:
                            patient = next(patients_left, None)
                            if patient is None:
                                break
                            pending[executor.submit(prepare_one, patient)] = patient
                    fill_workers()
                    while pending:
                        try:
                            completed, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                        except BaseException as error:
                            stop_error = stop_error or error
                            completed = {future for future in pending if future.done()}
                        for future in completed:
                            pending.pop(future)
                            try:
                                outcome = future.result()
                            except BaseException as error:
                                stop_error = stop_error or error
                                continue
                            if fatal_error:
                                hide_uncheckpointed(outcome)
                                continue
                            try:
                                update = checkpoint(outcome)
                            except BaseException as error:
                                fatal_error = error
                                hide_uncheckpointed(outcome)
                                continue
                            # Cancellation stops new submissions, but every active case
                            # is drained and checkpointed before releasing the output lock.
                            try:
                                emit(update)
                            except BaseException as error:
                                stop_error = stop_error or error
                        if stop_error or fatal_error:
                            for future in tuple(pending):
                                if future.cancel():
                                    pending.pop(future)
                        else:
                            fill_workers()
                if fatal_error:
                    raise fatal_error
                if stop_error:
                    raise stop_error
        result = dict(counts, manifest_path=str(manifest_path), candidates_path=str(catalog_path),
                      batch_count=len({r["batch_name"] for r in rows}), output_folder=str(initial),
                      parallel_workers=workers, effective_workers=effective_workers,
                      conversion_memory_budget_bytes=conversion_budget.capacity,
                      **_progress_timing(started, counts["processed"], counts["total"]))
        _write_csv(initial / "BatchDCMDataPrepare_summary.csv", [result], tuple(result))
        return result




class PreparationStopped(KeyboardInterrupt):
    """Stop only at a checkpoint, leaving the operation resumable."""


try:
    from PySide2.QtCore import QEvent, QObject, QThread, QTimer, Signal
    from PySide2.QtWidgets import QFileDialog
except ImportError:
    QThread = None


if QThread is not None:
    class _DCMWorker(QThread):
        progress = Signal(object)
        succeeded = Signal(object)
        failed = Signal(str)

        def __init__(self, function, arguments, parent=None):
            super().__init__(parent)
            self.function = function
            self.arguments = arguments

        def report(self, event):
            self.progress.emit(event)
            if self.isInterruptionRequested():
                raise PreparationStopped()

        def run(self):
            try:
                result = self.function(progress_callback=self.report, **self.arguments)
                self.succeeded.emit(result)
            except KeyboardInterrupt:
                self.failed.emit("Stopped at a checkpoint. Saved work can be resumed.")
            except Exception as error:
                self.failed.emit(_short_error(error))


    class _CloseGuard(QObject):
        def __init__(self, controller, parent):
            super().__init__(parent)
            self.controller = controller

        def eventFilter(self, watched, event):
            worker = self.controller.worker
            if event.type() == QEvent.Close and worker is not None and worker.isRunning():
                self.controller.Stop()
                self.controller.ui.Summary_Txt_BDDP.setPlainText(
                    "Stopping active cases. Close the window once the worker has stopped.")
                event.ignore()
                return True
            return False


class BatchDCMDataPrepare:
    """Thin page controller; the background worker never accesses Qt widgets."""

    def __init__(self, UI=None, Hedys=None):
        self.ui = UI
        self.worker = None
        self._controls = []
        self._last_timing = None
        self._stopping = False
        if UI is None:
            return
        if QThread is None:
            raise RuntimeError("PySide2 is required for the DCM page.")
        UI.InputFolder_Txt_BDDP.setText(DEFAULT_INPUT_FOLDER)
        UI.OutputFolder_Txt_BDDP.setText(DEFAULT_OUTPUT_FOLDER)
        UI.Workers_SB_BDDP.setValue(DEFAULT_PARALLEL_WORKERS)
        UI.InputBrowse_Btn_BDDP.clicked.connect(lambda: self._browse(UI.InputFolder_Txt_BDDP, True))
        UI.OutputBrowse_Btn_BDDP.clicked.connect(lambda: self._browse(UI.OutputFolder_Txt_BDDP, True))
        UI.OverridesBrowse_Btn_BDDP.clicked.connect(lambda: self._browse(UI.Overrides_Txt_BDDP, False, "CSV (*.csv)"))
        UI.Prepare_Btn_BDDP.clicked.connect(self.PrepareDataFromUI)
        UI.Stop_Btn_BDDP.clicked.connect(self.Stop)
        for name in ("InputFolder_Txt_BDDP", "OutputFolder_Txt_BDDP", "Overrides_Txt_BDDP",
                     "InputBrowse_Btn_BDDP", "OutputBrowse_Btn_BDDP", "OverridesBrowse_Btn_BDDP",
                     "CasesPerBatch_SB_BDDP", "CaseLimit_SB_BDDP", "Reprepare_CB_BDDP",
                     "Workers_SB_BDDP", "Prepare_Btn_BDDP"):
            self._controls.append(getattr(UI, name))
        window = getattr(Hedys, "ui", None) or UI
        self._close_guard = _CloseGuard(self, window)
        window.installEventFilter(self._close_guard)
        self._timing_timer = QTimer(UI)
        self._timing_timer.setInterval(1000)
        self._timing_timer.timeout.connect(self._refresh_timing)

    def _browse(self, widget, directory, file_filter="All files (*)"):
        if directory:
            selected = QFileDialog.getExistingDirectory(self.ui, "Choose folder", widget.text())
        else:
            selected = QFileDialog.getOpenFileName(self.ui, "Choose file", widget.text(), file_filter)[0]
        if selected:
            widget.setText(selected)

    def _start(self, function, arguments):
        if self.worker is not None:
            return
        for control in self._controls:
            control.setEnabled(False)
        self.ui.Stop_Btn_BDDP.setEnabled(True)
        self._stopping = False
        self._last_timing = (time.monotonic(), 0.0, None, False)
        self._refresh_timing()
        self._timing_timer.start()
        self.ui.Summary_Txt_BDDP.setPlainText("Starting; existing checkpoints will be reused.")
        self.worker = _DCMWorker(function, arguments, self.ui)
        self.worker.progress.connect(self._progress)
        self.worker.succeeded.connect(self._success)
        self.worker.failed.connect(lambda message: self.ui.Summary_Txt_BDDP.setPlainText(message))
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def PrepareDataFromUI(self):
        self._start(prepare_batch_data, dict(
            input_folder=self.ui.InputFolder_Txt_BDDP.text().strip(),
            output_folder=self.ui.OutputFolder_Txt_BDDP.text().strip(),
            cases_per_batch=self.ui.CasesPerBatch_SB_BDDP.value(),
            case_limit=self.ui.CaseLimit_SB_BDDP.value(),
            series_overrides=self.ui.Overrides_Txt_BDDP.text().strip() or None,
            reprepare_changed=self.ui.Reprepare_CB_BDDP.isChecked(),
            parallel_workers=self.ui.Workers_SB_BDDP.value()))

    def Stop(self):
        if self.worker is not None:
            self._stopping = True
            self.worker.requestInterruption()
            self.ui.Stop_Btn_BDDP.setEnabled(False)
            self.ui.Progress_Label_BDDP.setText("Stopping after active cases...")
            self._refresh_timing()

    def _progress(self, event):
        processed, total = int(event.get("processed", 0)), int(event.get("total", 0))
        self.ui.ProgressBar_BDDP.setRange(0, max(total, 1))
        self.ui.ProgressBar_BDDP.setValue(processed)
        text = "{0}/{1} | {2} | {3}".format(
            processed, total, event.get("case_id", event.get("current_case", "")), event.get("status", ""))
        if event.get("message"):
            text += " | " + event["message"]
        self.ui.Progress_Label_BDDP.setText(text)
        self._last_timing = (time.monotonic(), float(event.get("elapsed_seconds", 0)),
                             event.get("eta_seconds"), bool(total and processed >= total))
        self._refresh_timing()

    def _refresh_timing(self):
        if self._last_timing is None:
            return
        updated, elapsed, eta, complete = self._last_timing
        since = max(0.0, time.monotonic() - updated)
        remaining = max(0.0, eta - since) if eta is not None else None
        if remaining == 0 and not complete:
            remaining = None
        eta_text = "stopping active cases..." if self._stopping else _format_duration(remaining)
        self.ui.Timing_Label_BDDP.setText(
            "Elapsed: {0} | ETA: {1} | Workers: {2}".format(
                _format_duration(elapsed + since), eta_text, self.ui.Workers_SB_BDDP.value()))

    def _success(self, result):
        self.ui.Summary_Txt_BDDP.setPlainText(result.get("summary") or json.dumps(result, indent=2))

    def _finished(self):
        self._timing_timer.stop()
        self._refresh_timing()
        self.worker.deleteLater()
        self.worker = None
        for control in self._controls:
            control.setEnabled(True)
        self.ui.Stop_Btn_BDDP.setEnabled(False)


def _print_cli_progress(event):
    # Emit one short status line per checked case.
    print("{0}/{1} | {2} | {3}{4} | elapsed {5} | ETA {6} | workers {7}".format(
        event.get("processed", 0), event.get("total", 0),
        event.get("case_id", event.get("current_case", "")), event.get("status", ""),
        " | " + event["message"] if event.get("message") else "",
        _format_duration(event.get("elapsed_seconds")), _format_duration(event.get("eta_seconds")),
        event.get("parallel_workers", DEFAULT_PARALLEL_WORKERS)), file=sys.__stdout__, flush=True)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("operation", nargs="?", default="prepare", choices=("prepare",))
    parser.add_argument("--input-folder", default=DEFAULT_INPUT_FOLDER)
    parser.add_argument("--output-folder", default=DEFAULT_OUTPUT_FOLDER)
    parser.add_argument("--cases-per-batch", type=int, default=DEFAULT_CASES_PER_BATCH)
    parser.add_argument("--case-limit", type=int, default=0, help="0 selects all discovered patients.")
    parser.add_argument("--case", action="append", dest="selected_cases",
                        help="Exact case name or source-relative folder; repeat to select cases.")
    parser.add_argument("--series-overrides", help="CSV columns: source_relative_path (or case_id), series_uid.")
    parser.add_argument("--reprepare-changed", action="store_true")
    parser.add_argument("--parallel-workers", type=int, default=DEFAULT_PARALLEL_WORKERS,
                        help="Parallel case workers (1-24; default 24).")
    options = parser.parse_args(arguments)
    stop_requested = [False]
    previous_sigint = signal.getsignal(signal.SIGINT)

    def request_stop(_signal, _frame):
        stop_requested[0] = True
        print("Stop requested; waiting for active case checkpoints.", file=sys.__stderr__, flush=True)

    def progress(event):
        _print_cli_progress(event)
        if stop_requested[0]:
            raise PreparationStopped()

    signal.signal(signal.SIGINT, request_stop)
    try:
        result = prepare_batch_data(
            input_folder=options.input_folder, output_folder=options.output_folder,
            cases_per_batch=options.cases_per_batch, case_limit=options.case_limit,
            series_overrides=options.series_overrides, selected_cases=options.selected_cases,
            reprepare_changed=options.reprepare_changed, progress_callback=progress,
            parallel_workers=options.parallel_workers)
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except KeyboardInterrupt:
        print("Stopped. Saved preparation checkpoints can be resumed.", file=sys.stderr)
        return 130
    except Exception as error:
        print(_short_error(error), file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":
    sys.exit(main())
