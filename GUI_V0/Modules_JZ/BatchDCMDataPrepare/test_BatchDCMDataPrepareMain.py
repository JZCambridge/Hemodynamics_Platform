"""Small synthetic CT studies exercise physical geometry and batch bookkeeping.

Fixtures are valid DICOM CT instances written by SimpleITK/GDCM.  Expected
values are physical HU, not the on-disk stored pixel representation.
"""

import csv
import copy
import contextlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import uuid

import numpy as np
import SimpleITK as sitk


MODULE_DIRECTORY = Path(__file__).resolve().parent
if str(MODULE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(MODULE_DIRECTORY))

import BatchDCMDataPrepareMain as dcm  # noqa: E402


def new_uid():
    return "2.25." + str(uuid.uuid4().int)


def write_nonimage_ecg(path, study_uid, patient_id="TEST-001"):
    """Write a Part 10 ECG waveform object without any image PixelData.

    The small explicit-VR fixture uses the standard ECG storage SOP class.
    This avoids adding a DICOM-writing dependency for a non-image regression.
    """

    def element(group, tag, vr, value):
        payload = value if isinstance(value, bytes) else str(value).encode("ascii")
        if len(payload) % 2:
            payload += b"\0" if vr in ("UI", "OB", "OW", "SQ") else b" "
        header = struct.pack("<HH", group, tag) + vr.encode("ascii")
        if vr in ("OB", "OW", "SQ", "UN", "UT"):
            header += b"\0\0" + struct.pack("<I", len(payload))
        else:
            header += struct.pack("<H", len(payload))
        return header + payload

    def sequence_item(payload):
        return struct.pack("<HHI", 0xfffe, 0xe000, len(payload)) + payload

    sop_class = "1.2.840.10008.5.1.4.1.1.9.1.1"
    sop_uid, series_uid = new_uid(), new_uid()
    meta = b"".join((
        element(0x0002, 0x0001, "OB", b"\0\1"),
        element(0x0002, 0x0002, "UI", sop_class),
        element(0x0002, 0x0003, "UI", sop_uid),
        element(0x0002, 0x0010, "UI", "1.2.840.10008.1.2.1"),
        element(0x0002, 0x0012, "UI", "2.25.100000000000000000000000000000000001"),
    ))
    channel_source = b"".join((
        element(0x0008, 0x0100, "SH", "2:1"),
        element(0x0008, 0x0102, "SH", "MDC"),
        element(0x0008, 0x0104, "LO", "Lead I"),
    ))
    channel = b"".join((
        element(0x003a, 0x0202, "IS", "1"),
        element(0x003a, 0x0203, "SH", "Synthetic ECG"),
        element(0x003a, 0x0208, "SQ", sequence_item(channel_source)),
    ))
    waveform = b"".join((
        element(0x003a, 0x0004, "CS", "ORIGINAL"),
        element(0x003a, 0x0005, "US", struct.pack("<H", 1)),
        element(0x003a, 0x0010, "UL", struct.pack("<I", 4)),
        element(0x003a, 0x001a, "DS", "500"),
        element(0x003a, 0x0200, "SQ", sequence_item(channel)),
        element(0x5400, 0x1004, "US", struct.pack("<H", 16)),
        element(0x5400, 0x1006, "CS", "SS"),
        element(0x5400, 0x1010, "OW", struct.pack("<hhhh", 0, 1, 2, 0)),
    ))
    dataset = b"".join((
        element(0x0008, 0x0016, "UI", sop_class),
        element(0x0008, 0x0018, "UI", sop_uid),
        element(0x0008, 0x0020, "DA", "20200101"),
        element(0x0008, 0x0030, "TM", "080000"),
        element(0x0008, 0x0060, "CS", "ECG"),
        element(0x0010, 0x0010, "PN", "Synthetic^Patient"),
        element(0x0010, 0x0020, "LO", patient_id),
        element(0x0010, 0x0030, "DA", ""),
        element(0x0010, 0x0040, "CS", ""),
        element(0x0020, 0x000d, "UI", study_uid),
        element(0x0020, 0x000e, "UI", series_uid),
        element(0x0020, 0x0010, "SH", "SYNTHETIC"),
        element(0x0020, 0x0011, "IS", "99"),
        element(0x0020, 0x0013, "IS", "1"),
        element(0x5400, 0x0100, "SQ", sequence_item(waveform)),
    ))
    path = Path(path)
    path.write_bytes(b"\0" * 128 + b"DICM" +
                     element(0x0002, 0x0000, "UL", struct.pack("<I", len(meta))) +
                     meta + dataset)
    return series_uid


def read_manifest(result):
    with Path(result["manifest_path"]).open(
            "r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_ct_series(
        study_folder, count=4, series_uid=None, study_uid=None,
        patient_id="TEST-001", patient_name="Synthetic^Patient",
        description="BestDiast 75%", protocol="DS_CorCTA",
        study_date="20200101", study_time="080000", series_number=1,
        values=None, slope=1.0, intercept=-1024.0, positions=None,
        direction=None, image_type="ORIGINAL\\PRIMARY\\AXIAL",
        contrast="APPLIED", filename_prefix="slice", character_set=None):
    """Write one CT series with reversed filenames and 0.5-mm slice positions.

    ``SliceThickness`` deliberately differs from slice separation, as it does
    in the real cohort.  Setting the rescale metadata makes the writer encode
    stored values inversely; rereading therefore returns ``values`` in HU.
    """

    folder = Path(study_folder)
    folder.mkdir(parents=True, exist_ok=True)
    series_uid = series_uid or new_uid()
    study_uid = study_uid or new_uid()
    if values is None:
        values = np.arange(count * 4).reshape(count, 2, 2) * slope - 1000.0
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (count, 2, 2):
        raise ValueError("Fixture values must have shape (count, 2, 2).")
    volume = sitk.GetImageFromArray(values)
    volume.SetSpacing((0.7, 0.8, 0.5))
    volume.SetOrigin((10.0, 20.0, 30.0))
    if direction is not None:
        volume.SetDirection(direction)
    matrix = np.asarray(volume.GetDirection()).reshape(3, 3)
    orientation = "\\".join(str(v) for v in np.concatenate(
        (matrix[:, 0], matrix[:, 1])))
    paths = []
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    for z in range(count):
        image_slice = volume[:, :, z]
        position = volume.TransformIndexToPhysicalPoint((0, 0, z))
        if positions is not None:
            position = (position[0], position[1], float(positions[z]))
        tags = {
            "0008|0016": "1.2.840.10008.5.1.4.1.1.2",
            "0008|0018": new_uid(),
            "0008|0008": image_type,
            "0008|0020": study_date,
            "0008|0030": study_time,
            "0008|0060": "CT",
            "0008|103e": description,
            "0010|0010": patient_name,
            "0010|0020": patient_id[z] if isinstance(patient_id, list) else patient_id,
            "0018|0010": contrast,
            "0018|0015": "HEART",
            "0018|0050": "0.75",
            "0018|1030": protocol,
            "0018|1210": "I26f",
            "0020|000d": study_uid,
            "0020|000e": series_uid,
            "0020|0011": str(series_number),
            "0020|0013": str(z + 1),
            "0020|0032": "\\".join(str(v) for v in position),
            "0020|0037": orientation,
            "0028|0100": "16",
            "0028|0101": "16",
            "0028|0102": "15",
            "0028|0103": "1",
            "0028|1052": str(intercept),
            "0028|1053": str(slope),
            "0028|1054": "HU",
        }
        if character_set is not None:
            tags["0008|0005"] = character_set
        for key, value in tags.items():
            image_slice.SetMetaData(key, value)
        path = folder / ("{0}_{1:05d}.dcm".format(filename_prefix, count - z))
        writer.SetFileName(str(path))
        writer.Execute(image_slice)
        paths.append(path)
    return {
        "series_uid": series_uid,
        "study_uid": study_uid,
        "paths": paths,
        "image": volume,
        "values": values,
    }


def write_encoded_ct_series(folder, encoded_fields, character_set="GB18030", **kwargs):
    """Replace same-length ASCII values with exact declared-charset bytes.

    GDCM's writer does not transcode Python UTF-8 strings to every DICOM
    character set.  Replacing only known value bytes leaves the DICOM element
    lengths and pixel data unchanged and makes the test fixture unambiguous.
    """
    placeholders = {}
    for name, payload in encoded_fields.items():
        if not payload or not isinstance(payload, bytes):
            raise ValueError("Encoded fixture values must be nonempty bytes")
        seed = (name.upper() + "_METADATA_VALUE_") * 8
        placeholders[name] = seed[:len(payload)]
    kwargs.update(placeholders)
    fixture = write_ct_series(folder, character_set=character_set, **kwargs)
    for path in fixture["paths"]:
        content = path.read_bytes()
        for name, payload in encoded_fields.items():
            sentinel = placeholders[name].encode("ascii")
            if content.count(sentinel) != 1:
                raise ValueError("Fixture sentinel is not unique: " + name)
            content = content.replace(sentinel, payload, 1)
        path.write_bytes(content)
    return fixture


class BatchDCMDataPrepareTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.input = self.base / "input"
        self.output = self.base / "output"
        self.input.mkdir()

    def series(self, case_name="Exact_Case_Name", study_folder="scan", **kwargs):
        return write_ct_series(self.input / case_name / study_folder, **kwargs)

    def candidate(self, case_name="Exact_Case_Name", **kwargs):
        return dcm.select_series(
            dcm.inspect_patient_series(self.input / case_name), **kwargs)

    def prepare(self, **kwargs):
        # Most geometry/rerun tests deliberately use one case worker. Separate
        # tests below exercise overlap, ordering and graceful parallel stops.
        kwargs.setdefault("parallel_workers", 1)
        return dcm.prepare_batch_data(
            input_folder=self.input, output_folder=self.output, **kwargs)

    def destination(self, case_name="Exact_Case_Name", batch="batch_0"):
        return (self.output / "0_Initial_Segmentation" / batch / case_name /
                "Preproc" / "OriData" / "CTA.nii.gz")

    def interrupt_after_publication(self):
        """Leave a real published CTA with its last durable manifest still pending."""
        write_csv = dcm._write_csv
        manifest_writes = []

        def checkpoint(path, *arguments, **kwargs):
            if Path(path).name == dcm.MANIFEST_FILE_NAME:
                manifest_writes.append(path)
                if len(manifest_writes) == 2:
                    raise KeyboardInterrupt()
            return write_csv(path, *arguments, **kwargs)

        with mock.patch.object(dcm, "_write_csv", side_effect=checkpoint):
            with self.assertRaises(KeyboardInterrupt):
                self.prepare()
        self.assertTrue(self.destination().is_file())
        manifest = self.output / dcm.OUTPUT_FOLDER_NAME / dcm.MANIFEST_FILE_NAME
        row = read_manifest({"manifest_path": manifest})[0]
        self.assertEqual(row["preparation_status"], "pending")
        self.assertEqual(row["prepared_cta_sha256"], "")
        return manifest

    def test_recursive_discovery_preserves_names_and_ignores_metadata(self):
        self.series("Exact_Case_Name")
        self.series("Group/Nested_Patient")
        (self.input / "Empty_Patient").mkdir()
        metadata = self.input / "Group" / "log_dir"
        metadata.mkdir()
        (metadata / "total_dir.txt").write_text("metadata only", encoding="utf-8")
        relative = {p.relative_to(self.input).as_posix()
                    for p in dcm.discover_patient_folders(self.input)}
        self.assertEqual(relative, {
            "Exact_Case_Name", "Group/Nested_Patient", "Empty_Patient"})

    def test_preferred_phase_and_explicit_override(self):
        study_uid = new_uid()
        systole = self.series(
            description="BestSyst 35%", study_uid=study_uid, series_number=1,
            filename_prefix="systole")
        diastole = self.series(
            description="BestDiast 75%", study_uid=study_uid, series_number=9,
            filename_prefix="diastole")
        self.assertEqual(self.candidate()["series_uid"], diastole["series_uid"])
        chosen = self.candidate(override_uid=systole["series_uid"])
        self.assertEqual(chosen["series_uid"], systole["series_uid"])
        with self.assertRaises(ValueError):
            self.candidate(override_uid=new_uid())

    def test_latest_eligible_coronary_study_excludes_later_head_scan(self):
        self.series(study_folder="old", study_date="20200101")
        latest = self.series(study_folder="new", study_date="20210101")
        self.series(study_folder="head", study_date="20220101",
                    protocol="HeadAngio", description="CT-DSA Head")
        self.assertEqual(self.candidate()["series_uid"], latest["series_uid"])

    def test_scout_calcium_and_derived_series_are_not_candidates(self):
        good = self.series(filename_prefix="good")
        self.series(description="Topogram", image_type="ORIGINAL\\PRIMARY\\LOCALIZER",
                    filename_prefix="scout")
        self.series(description="CaScSeq", protocol="CaScSeq", contrast="",
                    filename_prefix="calcium")
        self.series(description="Coronary MPR", image_type="DERIVED\\SECONDARY\\MPR",
                    filename_prefix="mpr")
        self.assertEqual(self.candidate()["series_uid"], good["series_uid"])

    def test_numeric_only_phase_is_still_an_eligible_coronary_series(self):
        numeric = self.series(description="285ms")
        self.assertEqual(self.candidate()["series_uid"], numeric["series_uid"])

    def test_cardio_and_chinese_coronary_protocols_are_recognized(self):
        for protocol in ("Cardio CTA", "冠脉CTA", "冠状动脉CTA"):
            with self.subTest(protocol=protocol):
                if protocol.isascii():
                    fixture = self.series(protocol=protocol, description="BestDiast")
                else:
                    fixture = write_encoded_ct_series(
                        self.input / "Exact_Case_Name" / "scan",
                        {"protocol": protocol.encode("gb18030")}, description="BestDiast")
                chosen = self.candidate(override_uid=fixture["series_uid"])
                self.assertTrue(chosen["eligible"])
                self.assertEqual(chosen["protocol"], protocol)

    def test_declared_gb18030_decodes_chinese_metadata_and_utf8_csv_preserves_names(self):
        description, protocol, patient_name = "BestDiast 冠脉", "冠状动脉CTA", "测试^陆"
        fixture = write_encoded_ct_series(
            self.input / "Exact_Case_Name" / "scan", {
                "description": description.encode("gb18030"),
                "protocol": protocol.encode("gb18030"),
                "patient_name": patient_name.encode("gb18030"),
            })
        header = dcm._read_header(fixture["paths"][0])
        self.assertEqual(header["character_set"], "GB18030")
        self.assertEqual(header["description"], description)
        self.assertEqual(header["protocol"], protocol)
        self.assertEqual(header["patient_name"], patient_name)
        result = self.prepare()
        row = read_manifest(result)[0]
        self.assertEqual(row["preparation_status"], "prepared")
        self.assertEqual(row["ready_for_mask_generation"], "1")
        self.assertEqual(row["case_id"], "Exact_Case_Name")
        self.assertEqual(row["source_case_name"], "Exact_Case_Name")
        self.assertEqual(row["source_relative_path"], "Exact_Case_Name")
        self.assertEqual(row["patient_name"], patient_name)
        self.assertEqual(row["series_description"], description)
        self.assertEqual(row["protocol"], protocol)
        with Path(result["candidates_path"]).open("r", encoding="utf-8-sig", newline="") as stream:
            candidate = next(csv.DictReader(stream))
        self.assertEqual(candidate["case_id"], "Exact_Case_Name")
        self.assertEqual(candidate["patient_name"], patient_name)
        self.assertEqual(candidate["description"], description)
        self.assertEqual(candidate["protocol"], protocol)

    def test_gb18030_bytes_that_are_also_valid_utf8_follow_declared_charset(self):
        raw = "陆".encode("gb18030")
        self.assertEqual(raw.decode("utf-8"), "½")
        fixture = write_encoded_ct_series(
            self.input / "Exact_Case_Name" / "scan", {"description": raw})
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(fixture["paths"][0]))
        reader.ReadImageInformation()
        self.assertEqual(reader.GetMetaData("0008|103e").strip(), "½")
        self.assertEqual(dcm._read_header(fixture["paths"][0])["description"], "陆")
        result = self.prepare()
        self.assertEqual(read_manifest(result)[0]["series_description"], "陆")

    def test_gb18030_name_that_looks_like_utf8_whitespace_is_not_stripped(self):
        raw = b"\xc2\xa0"
        self.assertEqual(raw.decode("utf-8"), "\u00a0")
        expected_name = raw.decode("gb18030")
        self.assertEqual(expected_name, "聽")
        fixture = write_encoded_ct_series(
            self.input / "Exact_Case_Name" / "scan", {"patient_name": raw})
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(fixture["paths"][0]))
        reader.ReadImageInformation()
        self.assertEqual(reader.GetMetaData("0010|0010").strip(), "")
        self.assertEqual(dcm._read_header(fixture["paths"][0])["patient_name"], expected_name)
        row = read_manifest(self.prepare())[0]
        self.assertEqual(row["patient_name"], expected_name)
        self.assertEqual(row["case_id"], "Exact_Case_Name")

    def test_rejected_chinese_calcium_series_remains_readable_in_diagnostics(self):
        write_encoded_ct_series(self.input / "Exact_Case_Name" / "scan", {
            "description": "钙化积分".encode("gb18030"),
        }, protocol="CaScSeq", contrast="")
        result = self.prepare()
        row = read_manifest(result)[0]
        self.assertEqual(row["preparation_status"], "no_eligible_series")
        self.assertEqual(row["case_id"], "Exact_Case_Name")
        self.assertIn("CaScSeq", row["observed_protocols"])
        with Path(result["candidates_path"]).open("r", encoding="utf-8-sig", newline="") as stream:
            candidate = next(csv.DictReader(stream))
        self.assertEqual(candidate["description"], "钙化积分")
        self.assertEqual(candidate["case_id"], "Exact_Case_Name")
        self.assertTrue(candidate["reason"])
        self.assertFalse(self.destination().exists())

    def test_invalid_or_unknown_charset_is_escaped_with_warning_without_aborting_csv(self):
        for charset in ("GB18030", "UNKNOWN_CHARSET"):
            with self.subTest(charset=charset):
                # The final lead byte has no trail byte and cannot be decoded.
                raw = b"BROKEN\x81"
                fixture = write_encoded_ct_series(
                    self.input / "Exact_Case_Name" / "scan", {"description": raw},
                    character_set=charset)
                header = dcm._read_header(fixture["paths"][0])
                self.assertIn("\\x81", header["description"])
                self.assertTrue(header["metadata_encoding_warning"])
                header["description"].encode("utf-8")
                result = self.prepare(reprepare_changed=True)
                row = read_manifest(result)[0]
                self.assertEqual(row["preparation_status"], "prepared")
                self.assertEqual(row["case_id"], "Exact_Case_Name")
                self.assertIn("\\x81", row["series_description"])
                self.assertTrue(row["selection_warning"])
                Path(result["manifest_path"]).read_text(encoding="utf-8-sig")
                Path(result["candidates_path"]).read_text(encoding="utf-8-sig")

    def test_utf8_and_ascii_metadata_keep_their_declared_text(self):
        for charset, value in (("", "BestDiast 75%"), ("ISO_IR 6", "Synthetic^Patient"),
                               ("ISO_IR 192", "冠状动脉^患者")):
            with self.subTest(charset=charset):
                decoded, warning = dcm._decode_dicom_value(value, charset)
                self.assertEqual(decoded, value)
                self.assertFalse(warning)

    def test_nonimage_ecg_dicom_does_not_reject_valid_cta(self):
        source = self.series()
        waveform = self.input / "Exact_Case_Name" / "scan" / "waveform.dcm"
        ecg_uid = write_nonimage_ecg(waveform, source["study_uid"])
        with self.assertRaises(RuntimeError):
            sitk.ReadImage(str(waveform))
        candidates = dcm.inspect_patient_series(self.input / "Exact_Case_Name")
        self.assertNotIn(ecg_uid, {candidate["series_uid"] for candidate in candidates})
        selected = dcm.select_series(candidates)
        self.assertEqual(selected["series_uid"], source["series_uid"])
        self.assertEqual(len(selected["files"]), 4)
        result = self.prepare()
        self.assertEqual(read_manifest(result)[0]["preparation_status"], "prepared")
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(sitk.ReadImage(str(self.destination()))), source["values"])

    def test_different_patient_ids_across_studies_need_override(self):
        first = self.series(study_folder="one", patient_id="PATIENT-A")
        self.series(study_folder="two", patient_id="PATIENT-B")
        with self.assertRaises(ValueError):
            self.candidate()
        chosen = self.candidate(override_uid=first["series_uid"])
        self.assertEqual(chosen["patient_id"], "PATIENT-A")

    def test_override_cannot_waive_mixed_identity_within_selected_series(self):
        mixed = self.series(patient_id=["PATIENT-A", "PATIENT-A", "PATIENT-B", "PATIENT-A"])
        with self.assertRaises(ValueError):
            self.candidate(override_uid=mixed["series_uid"])

    def test_duplicate_slice_positions_are_rejected(self):
        self.series(positions=[30.0, 30.5, 30.5, 31.5])
        with self.assertRaises(ValueError):
            self.candidate()

    def test_missing_slice_gap_is_rejected(self):
        self.series(positions=[30.0, 30.5, 31.5, 32.0])
        with self.assertRaises(ValueError):
            self.candidate()

    def test_hu_calibration_and_actual_slice_spacing_are_preserved(self):
        source = self.series(slope=2.0)
        target = self.base / "converted.nii.gz"
        dcm.convert_series(self.candidate(), target)
        image = sitk.ReadImage(str(target))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(image), source["values"])
        np.testing.assert_allclose(image.GetSpacing(), (0.7, 0.8, 0.5), atol=1e-6)
        self.assertEqual(image.GetPixelID(), sitk.sitkInt16)

    def test_lps_reorientation_preserves_values_at_physical_locations(self):
        source = self.series(direction=(-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
        expected = sitk.DICOMOrient(source["image"], "LPS")
        target = self.base / "oriented.nii.gz"
        dcm.convert_series(self.candidate(), target)
        actual = sitk.ReadImage(str(target))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(actual),
                                      sitk.GetArrayFromImage(expected))
        np.testing.assert_allclose(actual.GetDirection(), expected.GetDirection(), atol=1e-6)
        np.testing.assert_allclose(actual.GetOrigin(), expected.GetOrigin(), atol=1e-5)
        np.testing.assert_allclose(actual.GetSpacing(), expected.GetSpacing(), atol=1e-6)

    def test_reversed_filenames_and_more_than_512_slices_keep_every_slice(self):
        source = self.series(count=513)
        target = self.base / "long_series.nii.gz"
        dcm.convert_series(self.candidate(), target)
        actual = sitk.ReadImage(str(target))
        self.assertEqual(actual.GetSize(), (2, 2, 513))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(actual), source["values"])

    def test_fractional_hu_are_not_silently_truncated(self):
        self.series(slope=0.5)
        target = self.base / "fractional.nii.gz"
        with self.assertRaises(ValueError):
            dcm.convert_series(self.candidate(), target)
        self.assertFalse(target.exists())

    def test_out_of_int16_range_is_not_silently_wrapped(self):
        values = np.arange(16).reshape(4, 2, 2) + 40000.0
        self.series(values=values, intercept=40000.0)
        target = self.base / "out_of_range.nii.gz"
        with self.assertRaises(ValueError):
            dcm.convert_series(self.candidate(), target)
        self.assertFalse(target.exists())

    def test_missing_zero_and_nonfinite_calibration_are_rejected_before_decode(self):
        self.series()
        valid = self.candidate()
        invalid = (("slope", ""), ("slope", "0"), ("slope", "nan"),
                   ("slope", "inf"), ("intercept", ""),
                   ("intercept", "nan"), ("intercept", "-inf"))
        for key, value in invalid:
            with self.subTest(key=key, value=value):
                candidate = copy.deepcopy(valid)
                candidate["_headers"][1][key] = value
                target = self.base / ("invalid_" + key + "_" + value + ".nii.gz")
                with self.assertRaisesRegex(ValueError, "rescale slope/intercept"):
                    dcm.convert_series(candidate, target)
                self.assertFalse(target.exists())

    def test_all_cases_logged_with_stable_batch_positions_and_empty_hole(self):
        a = self.series("A_Exact_Name", patient_name="Original^DICOM^Name")
        (self.input / "B_Empty").mkdir()
        self.series("C_Exact_Name")
        result = self.prepare(cases_per_batch=2)
        rows = {row["case_id"]: row for row in read_manifest(result)}
        self.assertEqual(set(rows), {"A_Exact_Name", "B_Empty", "C_Exact_Name"})
        self.assertEqual(rows["A_Exact_Name"]["source_case_name"], "A_Exact_Name")
        self.assertEqual(rows["A_Exact_Name"]["source_relative_path"], "A_Exact_Name")
        self.assertEqual(rows["A_Exact_Name"]["patient_name"], "Original^DICOM^Name")
        self.assertEqual(rows["A_Exact_Name"]["study_uid"], a["study_uid"])
        self.assertEqual(rows["A_Exact_Name"]["series_uid"], a["series_uid"])
        self.assertEqual(rows["A_Exact_Name"]["batch_name"], "batch_0")
        self.assertEqual(rows["B_Empty"]["batch_name"], "batch_0")
        self.assertEqual(rows["C_Exact_Name"]["batch_name"], "batch_1")
        self.assertEqual(rows["B_Empty"]["preparation_status"], "empty")
        self.assertEqual(rows["A_Exact_Name"]["ready_for_mask_generation"], "1")
        self.assertEqual(rows["B_Empty"]["ready_for_mask_generation"], "0")
        self.assertEqual(rows["C_Exact_Name"]["ready_for_mask_generation"], "1")
        self.assertTrue(self.destination("A_Exact_Name").is_file())
        self.assertTrue(self.destination("C_Exact_Name", "batch_1").is_file())
        for name, batch, exists in (("A_Exact_Name", "batch_0", True),
                                    ("B_Empty", "batch_0", False),
                                    ("C_Exact_Name", "batch_1", True)):
            marker = self.output / "0_Initial_Segmentation" / batch / name / "0.dcm"
            self.assertEqual(marker.exists(), exists)

    def test_identity_conflict_is_logged_without_marker_and_other_case_continues(self):
        self.series("A_Conflict", "one", patient_id="ONE")
        self.series("A_Conflict", "two", patient_id="TWO")
        self.series("B_Valid")
        result = self.prepare()
        rows = {row["case_id"]: row for row in read_manifest(result)}
        self.assertEqual(rows["A_Conflict"]["preparation_status"], "identity_conflict")
        self.assertEqual(rows["A_Conflict"]["ready_for_mask_generation"], "0")
        self.assertEqual(rows["B_Valid"]["ready_for_mask_generation"], "1")
        self.assertFalse((self.destination("A_Conflict").parents[2] / "0.dcm").exists())
        self.assertTrue(self.destination("B_Valid").is_file())

    def test_case_insensitive_name_collision_is_rejected(self):
        self.series("Group_A/Same_Name")
        self.series("Group_B/same_name")
        with self.assertRaises(ValueError):
            self.prepare()

    def test_unchanged_rerun_preserves_cta_bytes_and_assignment(self):
        self.series()
        first = self.prepare()
        before = self.destination().read_bytes()
        before_mtime = self.destination().stat().st_mtime_ns
        second = self.prepare()
        self.assertEqual(self.destination().read_bytes(), before)
        self.assertEqual(self.destination().stat().st_mtime_ns, before_mtime)
        self.assertEqual(read_manifest(first)[0]["batch_name"], "batch_0")
        self.assertEqual(read_manifest(second)[0]["preparation_status"], "unchanged")
        self.assertEqual(read_manifest(second)[0]["ready_for_mask_generation"], "1")

    def test_pending_publication_recovers_only_after_matching_verified_reconversion(self):
        source = self.series()
        self.interrupt_after_publication()
        published = self.destination().read_bytes()
        result = self.prepare()
        row = read_manifest(result)[0]
        self.assertEqual(row["preparation_status"], "prepared")
        self.assertEqual(row["case_id"], "Exact_Case_Name")
        self.assertEqual(row["source_case_name"], "Exact_Case_Name")
        self.assertEqual(row["series_uid"], source["series_uid"])
        self.assertEqual(row["prepared_cta_sha256"], dcm._sha256_file(self.destination()))
        self.assertEqual(self.destination().read_bytes(), published)
        self.assertTrue((self.destination().parents[2] / "0.dcm").is_file())
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(sitk.ReadImage(str(self.destination()))), source["values"])

    def test_pending_publication_with_unrelated_cta_is_not_adopted_or_overwritten(self):
        self.series()
        self.interrupt_after_publication()
        original = sitk.ReadImage(str(self.destination()))
        unrelated = sitk.GetImageFromArray(sitk.GetArrayFromImage(original) + 10)
        unrelated.CopyInformation(original)
        sitk.WriteImage(unrelated, str(self.destination()), True)
        unrelated_bytes = self.destination().read_bytes()
        result = self.prepare()
        row = read_manifest(result)[0]
        self.assertNotIn(row["preparation_status"], ("prepared", "unchanged"))
        self.assertIn("Uncheckpointed CTA does not match", row["preparation_error"])
        self.assertEqual(row["case_id"], "Exact_Case_Name")
        self.assertEqual(row["source_relative_path"], "Exact_Case_Name")
        self.assertEqual(row["prepared_cta_sha256"], "")
        self.assertEqual(row["ready_for_mask_generation"], "0")
        self.assertEqual(self.destination().read_bytes(), unrelated_bytes)
        self.assertFalse((self.destination().parents[2] / "0.dcm").exists())

    def test_changed_phase_requires_explicit_repreparation(self):
        study_uid = new_uid()
        self.series(description="BestDiast", study_uid=study_uid,
                    filename_prefix="diastole")
        alternate = self.series(
            description="BestSyst", study_uid=study_uid,
            values=np.arange(16).reshape(4, 2, 2) - 500.0,
            filename_prefix="systole")
        self.prepare()
        before = self.destination().read_bytes()
        override = {"Exact_Case_Name": alternate["series_uid"]}
        blocked = self.prepare(series_overrides=override)
        self.assertEqual(self.destination().read_bytes(), before)
        self.assertEqual(read_manifest(blocked)[0]["preparation_status"],
                         "change_requires_reprepare")
        self.assertEqual(read_manifest(blocked)[0]["ready_for_mask_generation"], "0")
        changed = self.prepare(series_overrides=override, reprepare_changed=True)
        self.assertEqual(read_manifest(changed)[0]["series_uid"], alternate["series_uid"])
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(sitk.ReadImage(str(self.destination()))),
            alternate["values"])

    def test_repreparing_changed_phase_invalidates_only_its_completion_records(self):
        study_uid = new_uid()
        self.series(description="BestDiast", study_uid=study_uid,
                    filename_prefix="diastole")
        alternate = self.series(description="BestSyst", study_uid=study_uid,
                    values=np.arange(16).reshape(4, 2, 2) - 500.0,
                    filename_prefix="systole")
        result = self.prepare()
        manifest_rows = read_manifest(result)
        manifest_rows[0].update(complete_segmentation="1", complete_centerline_csv="1",
                                complete_filter_mask="1", qa_status="PASS")
        dcm._write_csv(Path(result["manifest_path"]), manifest_rows,
                       tuple(manifest_rows[0]))
        case = self.destination().parents[2]
        previous_mask = self.destination().parent / "sc_labelled_coronary_segment.nii.gz"
        previous_mask.write_bytes(b"Previous output retained for manual inspection")
        ledger = case.parent / "Table" / "seg_record" / "batch_seg.csv"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        records = [{
            "case_id": name, "batch_name": "batch_0", "case_relative_path": "batch_0/" + name,
            "source_sha256": "old-source", "complete_segmentation": "1",
            "complete_centerline_csv": "1", "complete_filter_mask": "1",
            "run_segmentation": "1", "seg_exe_failed": "0", "seg_exe_er_msg": "",
        } for name in ("Exact_Case_Name", "Unrelated_Case")]
        with ledger.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(records[0]))
            writer.writeheader()
            writer.writerows(records)
        updated = self.prepare(series_overrides={"Exact_Case_Name": alternate["series_uid"]},
                               reprepare_changed=True)
        row = read_manifest(updated)[0]
        self.assertEqual(row["case_id"], "Exact_Case_Name")
        self.assertEqual(row["source_case_name"], "Exact_Case_Name")
        self.assertEqual(row["series_uid"], alternate["series_uid"])
        self.assertEqual(row["qa_status"], "NOT_RUN")
        for field in ("complete_segmentation", "complete_centerline_csv", "complete_filter_mask"):
            self.assertEqual(row[field], "0")
        # utf-8 deliberately catches a BOM that would corrupt the legacy case_id key.
        with ledger.open("r", encoding="utf-8", newline="") as stream:
            updated_records = list(csv.DictReader(stream))
        self.assertEqual(updated_records[0]["case_id"], "Exact_Case_Name")
        self.assertEqual(updated_records[0]["complete_segmentation"], "0")
        self.assertEqual(updated_records[0]["source_sha256"], "")
        self.assertEqual(updated_records[1], records[1])
        self.assertTrue(previous_mask.is_file())
        self.assertTrue(list(self.destination().parent.glob("CTA.previous.*.nii.gz")))

    def test_source_and_output_roots_must_be_disjoint(self):
        self.series()
        for output in (self.input, self.input / "processed", self.input.parent):
            with self.subTest(output=str(output)):
                with self.assertRaises(ValueError):
                    dcm.prepare_batch_data(input_folder=self.input, output_folder=output)

    def test_parallel_cases_overlap_with_parent_only_checkpoints_and_restore_itk_threads(self):
        for name in ("A_Exact_Name", "B_Exact_Name"):
            self.series(name)
        barrier = threading.Barrier(2)
        caller = threading.get_ident()
        workers, writers, itk_limits = set(), set(), []
        inspect = dcm.inspect_patient_series
        write_csv = dcm._write_csv
        previous_threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()

        def inspect_together(patient):
            workers.add(threading.get_ident())
            itk_limits.append(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads())
            barrier.wait(timeout=10)
            return inspect(patient)

        def parent_checkpoint(*arguments, **kwargs):
            writers.add(threading.get_ident())
            return write_csv(*arguments, **kwargs)

        with mock.patch.object(dcm, "inspect_patient_series", side_effect=inspect_together), \
                mock.patch.object(dcm, "_write_csv", side_effect=parent_checkpoint):
            result = self.prepare(parallel_workers=2)
        self.assertEqual(result["prepared"], 2)
        self.assertEqual(len(workers), 2, "Two cases did not run concurrently")
        self.assertNotIn(caller, workers)
        self.assertEqual(writers, {caller}, "Case workers wrote shared CSV checkpoints")
        self.assertEqual(itk_limits, [1, 1])
        self.assertEqual(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(), previous_threads)

    def test_parallel_completion_order_preserves_manifest_order_and_serial_cta_values(self):
        for name in ("A_Exact_Name", "B_Exact_Name", "C_Exact_Name"):
            self.series(name)
        serial = self.prepare(cases_per_batch=2)
        serial_rows = read_manifest(serial)
        parallel_output = self.base / "parallel_output"
        b_checkpoint = threading.Event()
        convert = dcm.convert_series
        events = []

        def convert_out_of_order(candidate, destination):
            name = Path(candidate["files"][0]).parent.parent.name
            if name == "A_Exact_Name" and not b_checkpoint.wait(10):
                raise RuntimeError("Second case never reached its checkpoint")
            return convert(candidate, destination)

        def progress(event):
            events.append(event)
            if event.get("case_id") == "B_Exact_Name":
                b_checkpoint.set()

        with mock.patch.object(dcm, "convert_series", side_effect=convert_out_of_order):
            parallel = dcm.prepare_batch_data(
                self.input, parallel_output, cases_per_batch=2,
                parallel_workers=2, progress_callback=progress)
        parallel_rows = read_manifest(parallel)
        self.assertEqual([event["case_id"] for event in events if event["processed"]][0],
                         "B_Exact_Name")
        self.assertEqual([row["case_id"] for row in parallel_rows],
                         ["A_Exact_Name", "B_Exact_Name", "C_Exact_Name"])
        for serial_row, parallel_row in zip(serial_rows, parallel_rows):
            for key in ("case_id", "source_case_name", "source_path", "source_relative_path",
                        "rank", "batch_name", "batch_position", "case_relative_path",
                        "series_uid", "source_dicom_sha256", "prepared_cta_sha256"):
                self.assertEqual(serial_row[key], parallel_row[key], key)
            serial_cta = self.output / dcm.OUTPUT_FOLDER_NAME / serial_row["case_relative_path"] / dcm.CTA_RELATIVE_PATH
            parallel_cta = parallel_output / dcm.OUTPUT_FOLDER_NAME / parallel_row["case_relative_path"] / dcm.CTA_RELATIVE_PATH
            self.assertEqual(serial_cta.read_bytes(), parallel_cta.read_bytes())
            self.assertTrue(dcm._same_grid(sitk.ReadImage(str(serial_cta)),
                                           sitk.ReadImage(str(parallel_cta))))
        for key in ("total", "processed", "prepared", "unchanged", "failed", "empty",
                    "identity_conflict", "batch_count"):
            self.assertEqual(serial[key], parallel[key], key)

    def test_parallel_repreparation_retains_both_shared_ledger_invalidations(self):
        overrides = {}
        for name in ("A_Exact_Name", "B_Exact_Name"):
            study = new_uid()
            self.series(name, description="BestDiast", study_uid=study,
                        filename_prefix="diastole")
            alternate = self.series(name, description="BestSyst", study_uid=study,
                                    filename_prefix="systole",
                                    values=np.arange(16).reshape(4, 2, 2) - 500.0)
            overrides[name] = alternate["series_uid"]
        prepared = self.prepare()
        ledger = Path(prepared["manifest_path"]).parent / "batch_0" / "Table" / "seg_record" / "batch_seg.csv"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        records = [{"case_id": name, "case_relative_path": "batch_0/" + name,
                    "complete_segmentation": "1", "complete_filter_mask": "1",
                    "run_segmentation": "1", "source_sha256": "old-source"}
                   for name in ("A_Exact_Name", "B_Exact_Name", "Unrelated_Case")]
        dcm._write_csv(ledger, records, tuple(records[0]), encoding="utf-8")
        barrier = threading.Barrier(2)
        convert, write_csv = dcm.convert_series, dcm._write_csv

        def convert_together(*arguments, **kwargs):
            converted = convert(*arguments, **kwargs)
            barrier.wait(timeout=10)
            return converted

        def slow_ledger_checkpoint(path, *arguments, **kwargs):
            # Exposes a lost read/modify/write update if the common ledger is
            # not locked while different case workers invalidate its rows.
            if Path(path) == ledger:
                time.sleep(0.15)
            return write_csv(path, *arguments, **kwargs)

        with mock.patch.object(dcm, "convert_series", side_effect=convert_together), \
                mock.patch.object(dcm, "_write_csv", side_effect=slow_ledger_checkpoint):
            result = self.prepare(parallel_workers=2, series_overrides=overrides,
                                  reprepare_changed=True)
        self.assertEqual(result["prepared"], 2)
        with ledger.open("r", encoding="utf-8", newline="") as stream:
            updated = list(csv.DictReader(stream))
        for row in updated[:2]:
            self.assertEqual(row["complete_segmentation"], "0")
            self.assertEqual(row["complete_filter_mask"], "0")
            self.assertEqual(row["run_segmentation"], "0")
            self.assertEqual(row["source_sha256"], "")
        self.assertEqual(updated[2], records[2])

    def test_parallel_stop_drains_active_cases_and_checkpoints_their_cta_hashes(self):
        names = ["Case_{0}".format(index) for index in range(6)]
        for name in names:
            self.series(name)
        barrier = threading.Barrier(3)
        release = threading.Event()
        started, stopped = set(), []
        inspect, convert = dcm.inspect_patient_series, dcm.convert_series
        previous_threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()

        def start_three(patient):
            started.add(patient.name)
            barrier.wait(timeout=10)
            return inspect(patient)

        def finish_first_case(candidate, destination):
            name = Path(candidate["files"][0]).parent.parent.name
            if name != names[0] and not release.wait(10):
                raise RuntimeError("Stop did not release active cases")
            return convert(candidate, destination)

        def stop_after_first_checkpoint(event):
            if event["processed"] and not stopped:
                stopped.append(True)
                release.set()
                raise dcm.PreparationStopped()

        with mock.patch.object(dcm, "inspect_patient_series", side_effect=start_three), \
                mock.patch.object(dcm, "convert_series", side_effect=finish_first_case):
            try:
                with self.assertRaises(dcm.PreparationStopped):
                    self.prepare(parallel_workers=3, progress_callback=stop_after_first_checkpoint)
            finally:
                release.set()
        self.assertEqual(started, set(names[:3]), "New cases started after Stop was requested")
        manifest = self.output / dcm.OUTPUT_FOLDER_NAME / dcm.MANIFEST_FILE_NAME
        rows = read_manifest({"manifest_path": manifest})
        self.assertEqual(len(rows), 6)
        for row in rows:
            cta = self.destination(row["case_id"])
            marker = cta.parents[2] / "0.dcm"
            if row["case_id"] in started:
                self.assertEqual(row["preparation_status"], "prepared")
                self.assertEqual(row["ready_for_mask_generation"], "1")
                self.assertEqual(row["prepared_cta_sha256"], dcm._sha256_file(cta))
                self.assertTrue(marker.is_file())
            else:
                self.assertEqual(row["preparation_status"], "pending")
                self.assertFalse(cta.exists())
                self.assertFalse(marker.exists())
        self.assertFalse(list(self.output.rglob(".prepare_*")))
        self.assertEqual(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(), previous_threads)

    def test_parallel_worker_count_is_validated_and_defaults_to_twenty_four(self):
        self.series()
        for invalid in (0, -1, 25, 1.5, True):
            with self.subTest(parallel_workers=invalid), self.assertRaises(ValueError):
                self.prepare(parallel_workers=invalid)
        events = []
        result = dcm.prepare_batch_data(self.input, self.output, progress_callback=events.append)
        self.assertEqual(result["prepared"], 1)
        self.assertEqual(events[0]["processed"], 0)
        self.assertEqual(events[0]["status"], "starting")
        self.assertEqual(events[0]["case_id"], "")
        self.assertIsNone(events[0]["eta_seconds"])
        self.assertTrue(all(event["parallel_workers"] == 24 for event in events))
        self.assertEqual(events[-1]["processed"], 1)
        self.assertEqual(events[-1]["eta_seconds"], 0)
        self.assertGreater(events[-1]["elapsed_seconds"], 0)
        self.assertGreater(events[-1]["cases_per_second"], 0)

    def test_parallel_csv_failure_hides_uncheckpointed_markers_and_rerun_recovers(self):
        for name in ("A_Exact_Name", "B_Exact_Name"):
            self.series(name)
        barrier = threading.Barrier(2)
        csv_failed = threading.Event()
        inspect, convert, write_csv = dcm.inspect_patient_series, dcm.convert_series, dcm._write_csv
        manifest_writes = []

        def inspect_together(patient):
            barrier.wait(timeout=10)
            return inspect(patient)

        def convert_after_failed_checkpoint(candidate, destination):
            if Path(candidate["files"][0]).parent.parent.name == "B_Exact_Name":
                if not csv_failed.wait(10):
                    raise RuntimeError("First case never reached the failed checkpoint")
            return convert(candidate, destination)

        def fail_second_manifest_write(path, *arguments, **kwargs):
            if Path(path).name == dcm.MANIFEST_FILE_NAME:
                manifest_writes.append(path)
                if len(manifest_writes) == 2:
                    csv_failed.set()
                    raise OSError("Synthetic manifest disk failure")
            return write_csv(path, *arguments, **kwargs)

        with mock.patch.object(dcm, "inspect_patient_series", side_effect=inspect_together), \
                mock.patch.object(dcm, "convert_series", side_effect=convert_after_failed_checkpoint), \
                mock.patch.object(dcm, "_write_csv", side_effect=fail_second_manifest_write):
            try:
                with self.assertRaisesRegex(OSError, "Synthetic manifest disk failure"):
                    self.prepare(parallel_workers=2)
            finally:
                csv_failed.set()
        manifest = self.output / dcm.OUTPUT_FOLDER_NAME / dcm.MANIFEST_FILE_NAME
        rows = read_manifest({"manifest_path": manifest})
        for row in rows:
            cta = self.destination(row["case_id"])
            self.assertTrue(cta.is_file(), "Active conversion did not drain")
            self.assertEqual(row["preparation_status"], "pending")
            self.assertEqual(row["prepared_cta_sha256"], "")
            self.assertEqual(row["ready_for_mask_generation"], "0")
            self.assertFalse((cta.parents[2] / "0.dcm").exists(),
                             "Uncheckpointed CTA was exposed to Batch Preprocessing")
        self.assertFalse(list(self.output.rglob(".prepare_*")))
        recovered = self.prepare(parallel_workers=2)
        self.assertEqual(recovered["prepared"], 2)
        for row in read_manifest(recovered):
            cta = self.destination(row["case_id"])
            self.assertEqual(row["prepared_cta_sha256"], dcm._sha256_file(cta))
            self.assertTrue((cta.parents[2] / "0.dcm").is_file())

    def test_interrupt_while_waiting_still_drains_and_checkpoints_active_cases(self):
        for name in ("A_Exact_Name", "B_Exact_Name"):
            self.series(name)
        both_started, interrupted = threading.Event(), threading.Event()
        barrier = threading.Barrier(2, action=both_started.set)
        inspect, convert, wait = dcm.inspect_patient_series, dcm.convert_series, dcm.wait
        waits = []

        def inspect_together(patient):
            barrier.wait(timeout=10)
            return inspect(patient)

        def conversion_waits_for_interrupt(*arguments, **kwargs):
            if not interrupted.wait(10):
                raise RuntimeError("Test never interrupted the coordinator")
            return convert(*arguments, **kwargs)

        def interrupt_first_wait(*arguments, **kwargs):
            waits.append(True)
            if len(waits) == 1:
                if not both_started.wait(10):
                    raise RuntimeError("Case workers never started")
                interrupted.set()
                raise KeyboardInterrupt()
            return wait(*arguments, **kwargs)

        with mock.patch.object(dcm, "inspect_patient_series", side_effect=inspect_together), \
                mock.patch.object(dcm, "convert_series", side_effect=conversion_waits_for_interrupt), \
                mock.patch.object(dcm, "wait", side_effect=interrupt_first_wait):
            try:
                with self.assertRaises(KeyboardInterrupt):
                    self.prepare(parallel_workers=2)
            finally:
                interrupted.set()
        manifest = self.output / dcm.OUTPUT_FOLDER_NAME / dcm.MANIFEST_FILE_NAME
        rows = read_manifest({"manifest_path": manifest})
        for row in rows:
            cta = self.destination(row["case_id"])
            self.assertEqual(row["preparation_status"], "prepared")
            self.assertEqual(row["ready_for_mask_generation"], "1")
            self.assertEqual(row["prepared_cta_sha256"], dcm._sha256_file(cta))
            self.assertTrue((cta.parents[2] / "0.dcm").is_file())
        self.assertFalse(list(self.output.rglob(".prepare_*")))

    def test_default_twenty_four_workers_preserve_each_cases_pixels_and_identity(self):
        fixtures = {}
        for index in range(24):
            name = "Exact_Case_{0:02d}".format(index)
            fixtures[name] = self.series(
                name, patient_id=name, values=np.arange(16).reshape(4, 2, 2) + index * 20 - 1000)
        barrier = threading.Barrier(24)
        workers = set()
        inspect = dcm.inspect_patient_series

        def inspect_together(patient):
            workers.add(threading.get_ident())
            barrier.wait(timeout=20)
            return inspect(patient)

        with mock.patch.object(dcm, "inspect_patient_series", side_effect=inspect_together):
            result = dcm.prepare_batch_data(self.input, self.output, cases_per_batch=7)
        self.assertEqual(len(workers), 24)
        self.assertEqual(result["prepared"], 24)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["batch_count"], 4)
        rows = read_manifest(result)
        self.assertEqual([row["case_id"] for row in rows], sorted(fixtures))
        for rank, row in enumerate(rows, start=1):
            source = fixtures[row["case_id"]]
            self.assertEqual(int(row["rank"]), rank)
            self.assertEqual(row["patient_id"], row["case_id"])
            self.assertEqual(row["series_uid"], source["series_uid"])
            cta = Path(result["manifest_path"]).parent / row["case_relative_path"] / dcm.CTA_RELATIVE_PATH
            self.assertEqual(row["prepared_cta_sha256"], dcm._sha256_file(cta))
            actual = sitk.ReadImage(str(cta))
            np.testing.assert_array_equal(sitk.GetArrayFromImage(actual), source["values"])
            self.assertTrue(dcm._same_grid(actual, source["image"]))

    def test_parallel_case_failure_keeps_other_cases_and_empty_folders_logged(self):
        self.series("A_Broken")
        (self.input / "B_Empty").mkdir()
        self.series("C_Valid")
        inspect = dcm.inspect_patient_series

        def inspect_with_one_failure(patient):
            if patient.name == "A_Broken":
                raise ValueError("Synthetic damaged DICOM case")
            return inspect(patient)

        with mock.patch.object(dcm, "inspect_patient_series", side_effect=inspect_with_one_failure):
            result = self.prepare(parallel_workers=3)
        self.assertEqual((result["processed"], result["failed"], result["empty"],
                          result["prepared"]), (3, 1, 1, 1))
        rows = {row["case_id"]: row for row in read_manifest(result)}
        self.assertEqual(rows["A_Broken"]["ready_for_mask_generation"], "0")
        self.assertIn("Synthetic damaged DICOM case", rows["A_Broken"]["preparation_error"])
        self.assertEqual(rows["B_Empty"]["preparation_status"], "empty")
        self.assertEqual(rows["C_Valid"]["ready_for_mask_generation"], "1")
        self.assertEqual(rows["C_Valid"]["prepared_cta_sha256"],
                         dcm._sha256_file(self.destination("C_Valid")))
        self.assertFalse((self.destination("A_Broken").parents[2] / "0.dcm").exists())
        self.assertFalse((self.destination("B_Empty").parents[2] / "0.dcm").exists())

    def test_elapsed_time_and_eta_use_completed_cases_in_current_run(self):
        starting = dcm._progress_timing(100, 0, 8, now=110)
        self.assertEqual(starting["elapsed_seconds"], 10)
        self.assertIsNone(starting["eta_seconds"])
        timing = dcm._progress_timing(100, 2, 8, now=110)
        self.assertEqual(timing["elapsed_seconds"], 10)
        self.assertEqual(timing["eta_seconds"], 30)
        self.assertAlmostEqual(timing["cases_per_second"], 0.2)
        completed = dcm._progress_timing(100, 8, 8, now=140)
        self.assertEqual(completed["eta_seconds"], 0)
        self.assertEqual(dcm._format_duration(3661), "01:01:01")
        self.assertEqual(dcm._format_duration(None), "estimating...")

    def test_conversion_memory_budget_excludes_an_oversized_case_and_releases_on_error(self):
        budget = dcm._ConversionBudget(10)
        first_entered, release_first = threading.Event(), threading.Event()
        second_attempted, second_entered = threading.Event(), threading.Event()
        failures = []

        def oversized_case():
            try:
                # A single case larger than the normal budget is allowed alone.
                with budget.reserve(20):
                    first_entered.set()
                    if not release_first.wait(5):
                        raise RuntimeError("Test did not release the first conversion")
                    raise ValueError("Synthetic conversion failure")
            except ValueError:
                pass
            except Exception as error:
                failures.append(error)

        def next_case():
            try:
                second_attempted.set()
                with budget.reserve(6):
                    second_entered.set()
            except Exception as error:
                failures.append(error)

        first = threading.Thread(target=oversized_case, daemon=True)
        second = threading.Thread(target=next_case, daemon=True)
        first.start()
        try:
            self.assertTrue(first_entered.wait(5), "An oversized case could not run alone")
            second.start()
            self.assertTrue(second_attempted.wait(5))
            self.assertFalse(second_entered.wait(0.05), "Conversion memory budget was exceeded")
        finally:
            release_first.set()
            first.join(5)
            if second.ident is not None:
                second.join(5)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertFalse(failures, failures)
        self.assertTrue(second_entered.is_set(), "Failed conversion did not release its reservation")

    def test_overlapping_itk_thread_limits_restore_only_after_all_preparations_exit(self):
        previous = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
        first_entered, first_exited = threading.Event(), threading.Event()
        second_entered, release_second = threading.Event(), threading.Event()
        failures = []

        def first_preparation():
            try:
                with dcm._single_itk_thread():
                    first_entered.set()
                    if not second_entered.wait(5):
                        raise RuntimeError("Second preparation could not acquire its thread limit")
            except Exception as error:
                failures.append(error)
            finally:
                first_exited.set()

        def second_preparation():
            try:
                if not first_entered.wait(5):
                    raise RuntimeError("First preparation never started")
                with dcm._single_itk_thread():
                    second_entered.set()
                    if not release_second.wait(5):
                        raise RuntimeError("Test did not release the second preparation")
            except Exception as error:
                failures.append(error)

        first = threading.Thread(target=first_preparation, daemon=True)
        second = threading.Thread(target=second_preparation, daemon=True)
        first.start()
        second.start()
        try:
            self.assertTrue(first_exited.wait(5))
            self.assertTrue(second_entered.is_set())
            self.assertEqual(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(), 1)
        finally:
            release_second.set()
            first.join(5)
            second.join(5)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertFalse(failures, failures)
        self.assertEqual(sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(), previous)

    def test_cli_progress_shows_worker_count_elapsed_and_time_remaining(self):
        stream = io.StringIO()
        with mock.patch.object(dcm.sys, "__stdout__", stream):
            dcm._print_cli_progress({
                "processed": 2, "total": 8, "case_id": "Exact_Case_Name",
                "status": "prepared", "parallel_workers": 24,
                "elapsed_seconds": 10, "eta_seconds": 30, "cases_per_second": 0.2,
            })
        line = stream.getvalue()
        for value in ("2/8", "Exact_Case_Name", "24", "00:00:10", "00:00:30"):
            self.assertIn(value, line)

    def test_cli_prepare_uses_editable_values(self):
        operations = []

        def prepare(**arguments):
            operations.append("prepare")
            callback = arguments.pop("progress_callback")
            self.assertEqual(arguments, dict(
                input_folder=str(self.input), output_folder=str(self.output),
                cases_per_batch=7, case_limit=3, series_overrides="overrides.csv",
                selected_cases=["Group/Exact_Case_Name"], reprepare_changed=True,
                parallel_workers=6))
            callback({"processed": 3, "total": 3, "status": "prepared"})
            return {"summary": "Synthetic preparation completed"}

        options = ["prepare", "--input-folder", str(self.input), "--output-folder", str(self.output),
                   "--cases-per-batch", "7", "--case-limit", "3",
                   "--case", "Group/Exact_Case_Name",
                   "--series-overrides", "overrides.csv", "--reprepare-changed",
                   "--parallel-workers", "6"]
        stdout = io.StringIO()
        with mock.patch.object(dcm, "prepare_batch_data", side_effect=prepare), \
                mock.patch.object(dcm, "_print_cli_progress"), contextlib.redirect_stdout(stdout):
            self.assertEqual(dcm.main(options), 0)
        self.assertEqual(operations, ["prepare"])
        self.assertIn('"summary": "Synthetic preparation completed"', stdout.getvalue())
        self.assertFalse((self.output / "0_Initial_Segmentation" /
                          "BatchDCMDataPrepare_job.csv").exists())

    def test_cli_prepare_failure_or_stop_retains_preparation_checkpoint(self):
        options = ["prepare", "--input-folder", str(self.input), "--output-folder", str(self.output)]
        checkpoint = self.output / "0_Initial_Segmentation" / "preparation_checkpoint.txt"
        for exception, expected_code in (
                (RuntimeError("Synthetic preparation failure"), 1),
                (KeyboardInterrupt(), 130)):
            def prepare(**arguments):
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_text("Saved preparation", encoding="utf-8")
                arguments["progress_callback"]({"processed": 1, "total": 1, "status": "prepared"})
                raise exception

            with self.subTest(error=type(exception).__name__), \
                    mock.patch.object(dcm, "prepare_batch_data", side_effect=prepare), \
                    mock.patch.object(dcm, "_print_cli_progress"), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(dcm.main(options), expected_code)
                self.assertEqual(checkpoint.read_text(encoding="utf-8"), "Saved preparation")

    def test_cli_defaults_to_prepare_and_rejects_removed_pipeline_options(self):
        with mock.patch.object(dcm, "prepare_batch_data", return_value={"prepared": 0}) as prepare, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(dcm.main(["--input-folder", str(self.input),
                                      "--output-folder", str(self.output)]), 0)
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(prepare.call_args[1]["parallel_workers"], 24)
        for removed in (["run"], ["all"], ["--exe-path", "fake.exe"],
                        ["--timeout-minutes", "2"], ["--rerun-failed"]):
            with self.subTest(removed=removed), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    dcm.main(removed)
                self.assertEqual(error.exception.code, 2)
        self.assertFalse(hasattr(dcm, "run_prepared_batches"))

    def test_standalone_preparation_never_imports_or_launches_downstream_pipeline(self):
        self.series()
        # A fresh interpreter makes the import check independent of the legacy
        # regression suites; blocking Popen catches any accidental EXE launch.
        script = """
import json
import subprocess
import sys
from unittest import mock
sys.path.insert(0, sys.argv[1])
import BatchDCMDataPrepareMain as dcm
with mock.patch.object(subprocess, 'Popen', side_effect=AssertionError('Unexpected process')):
    result = dcm.prepare_batch_data(sys.argv[2], sys.argv[3])
assert result['prepared'] == 1, result
for module_name in sys.modules:
    assert not any(part in module_name for part in (
        'BatchCoronary', 'CenterlineGeneration', 'Centerline_Extraction')), module_name
print(json.dumps({'prepared': result['prepared']}))
"""
        completed = subprocess.run(
            [sys.executable, "-c", script, str(MODULE_DIRECTORY),
             str(self.input), str(self.output)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
            timeout=60, check=False)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["prepared"], 1)
        self.assertTrue(self.destination().is_file())


if __name__ == "__main__":
    unittest.main()
