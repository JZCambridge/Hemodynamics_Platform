"""Preparation page workers and the existing Batch Preprocessing handoff."""

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
import SimpleITK as sitk


GUI_ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS_ROOT = GUI_ROOT.parent / "Functions_JZ"
for import_path in (GUI_ROOT, FUNCTIONS_ROOT):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

# Match platform startup: import legacy plotting dependencies before QApplication.
from Modules_YL.BatchCoronary import BatchCoronaryMain as batch  # noqa: E402
from Modules_JZ.BatchDCMDataPrepare import BatchDCMDataPrepareMain as dcm  # noqa: E402
from Modules_JZ.BatchDCMDataPrepare.test_BatchDCMDataPrepareMain import (  # noqa: E402
    read_manifest, write_ct_series,
)


class PageWorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide2.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from PySide2.QtUiTools import QUiLoader
        self.window = QUiLoader().load(str(GUI_ROOT / "ui" / "BatchDCMDataPrepare.ui"))
        self.assertIsNotNone(self.window)
        self.controller = dcm.BatchDCMDataPrepare(UI=self.window)
        self.addCleanup(self.window.deleteLater)

    def finish_worker(self):
        deadline = time.monotonic() + 10
        while self.controller.worker is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        if self.controller.worker is not None:
            self.controller.worker.requestInterruption()
            self.controller.worker.wait(10000)
            self.app.processEvents()
        self.assertIsNone(self.controller.worker, "UI worker did not finish/release itself")

    def test_prepare_button_uses_background_function_and_editable_values(self):
        from PySide2.QtCore import QThread
        calls = []

        def completed(**arguments):
            callback = arguments.pop("progress_callback")
            calls.append((arguments, QThread.currentThread() != self.app.thread()))
            callback({"processed": 1, "total": 1, "case_id": "EXACT_Case_Name",
                      "status": "prepared", "parallel_workers": 7,
                      "elapsed_seconds": 12, "eta_seconds": 0, "cases_per_second": 1 / 12})
            return {"summary": "Completed synthetic preparation"}

        self.window.InputFolder_Txt_BDDP.setText("INPUT_EDITED")
        self.window.OutputFolder_Txt_BDDP.setText("OUTPUT_EDITED")
        self.window.Overrides_Txt_BDDP.setText("OVERRIDES_EDITED")
        self.window.CasesPerBatch_SB_BDDP.setValue(7)
        self.window.CaseLimit_SB_BDDP.setValue(3)
        self.assertEqual(self.window.Workers_SB_BDDP.value(), 24)
        self.assertEqual(self.window.Workers_SB_BDDP.minimum(), 1)
        self.assertEqual(self.window.Workers_SB_BDDP.maximum(), 24)
        self.window.Workers_SB_BDDP.setValue(7)
        self.window.Reprepare_CB_BDDP.setChecked(True)
        with mock.patch.object(dcm, "prepare_batch_data", side_effect=completed):
            self.window.Prepare_Btn_BDDP.click()
            self.assertFalse(self.window.Prepare_Btn_BDDP.isEnabled())
            self.assertFalse(self.window.InputFolder_Txt_BDDP.isEnabled())
            self.assertFalse(self.window.Workers_SB_BDDP.isEnabled())
            self.finish_worker()
        self.assertTrue(calls[0][1], "Preparation ran on the GUI thread")
        self.assertEqual(calls[0][0], dict(
            input_folder="INPUT_EDITED", output_folder="OUTPUT_EDITED",
            series_overrides="OVERRIDES_EDITED", cases_per_batch=7, case_limit=3,
            reprepare_changed=True, parallel_workers=7))
        self.assertTrue(self.window.Prepare_Btn_BDDP.isEnabled())
        self.assertTrue(self.window.InputFolder_Txt_BDDP.isEnabled())
        self.assertTrue(self.window.Workers_SB_BDDP.isEnabled())
        self.assertFalse(self.window.Stop_Btn_BDDP.isEnabled())
        self.assertEqual(self.window.ProgressBar_BDDP.value(), 1)
        self.assertIn("EXACT_Case_Name", self.window.Progress_Label_BDDP.text())
        self.assertIn("00:00:12", self.window.Timing_Label_BDDP.text())
        self.assertIn("00:00:00", self.window.Timing_Label_BDDP.text())
        self.assertEqual(self.window.Summary_Txt_BDDP.toPlainText(),
                         "Completed synthetic preparation")
        self.assertFalse(hasattr(self.window, "Run_Btn_BDDP"))
        self.assertFalse(hasattr(self.window, "Executable_Txt_BDDP"))

    def test_progress_displays_estimating_until_current_run_has_completed_cases(self):
        self.controller._progress({
            "processed": 0, "total": 1044, "case_id": "", "status": "starting",
            "parallel_workers": 24, "elapsed_seconds": 0, "eta_seconds": None,
            "cases_per_second": 0,
        })
        self.assertIn("estimating", self.window.Timing_Label_BDDP.text().lower())
        self.assertEqual(self.window.ProgressBar_BDDP.value(), 0)
        self.controller._progress({
            "processed": 2, "total": 8, "case_id": "Exact_Case_Name", "status": "prepared",
            "parallel_workers": 24, "elapsed_seconds": 10, "eta_seconds": 30,
            "cases_per_second": 0.2,
        })
        self.assertIn("00:00:10", self.window.Timing_Label_BDDP.text())
        self.assertIn("00:00:30", self.window.Timing_Label_BDDP.text())
        self.assertIn("24", self.window.Timing_Label_BDDP.text())
        self.assertEqual(self.window.ProgressBar_BDDP.value(), 2)

    def test_background_failure_is_visible_and_controls_are_reenabled(self):
        with mock.patch.object(dcm, "prepare_batch_data",
                               side_effect=ValueError("Synthetic preparation failure")):
            self.window.Prepare_Btn_BDDP.click()
            self.finish_worker()
        self.assertIn("Synthetic preparation failure", self.window.Summary_Txt_BDDP.toPlainText())
        self.assertTrue(self.window.Prepare_Btn_BDDP.isEnabled())
        self.assertTrue(self.window.OutputFolder_Txt_BDDP.isEnabled())
        self.assertFalse(self.window.Stop_Btn_BDDP.isEnabled())

    def test_stop_requests_interruption_and_returns_at_next_checkpoint(self):
        started, release = threading.Event(), threading.Event()
        continued = []

        def operation(**arguments):
            started.set()
            if not release.wait(5):
                raise RuntimeError("Test did not release background operation")
            arguments["progress_callback"]({"processed": 1, "total": 2, "status": "prepared"})
            continued.append(True)
            return {"summary": "Should have stopped at the checkpoint"}

        with mock.patch.object(dcm, "prepare_batch_data", side_effect=operation):
            self.window.Prepare_Btn_BDDP.click()
            try:
                self.assertTrue(started.wait(5))
                self.assertTrue(self.window.Stop_Btn_BDDP.isEnabled())
                self.window.Stop_Btn_BDDP.click()
                self.assertTrue(self.controller.worker.isInterruptionRequested())
                self.assertFalse(self.window.Stop_Btn_BDDP.isEnabled())
            finally:
                release.set()
                self.finish_worker()
        self.assertFalse(continued)
        self.assertIn("Stopped at a checkpoint", self.window.Summary_Txt_BDDP.toPlainText())
        self.assertTrue(self.window.Prepare_Btn_BDDP.isEnabled())

    def test_prepared_cta_is_discovered_by_existing_batch_preprocessing_page(self):
        """Use its real UI and initialization with processing stages unchecked."""
        from PySide2.QtUiTools import QUiLoader
        from PySide2.QtWidgets import QCheckBox

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_folder = root / "input"
            source = write_ct_series(input_folder / "Group" / "EXACT_Case_Name" / "scan")
            (input_folder / "Group" / "Empty_Case").mkdir()
            prepared = dcm.prepare_batch_data(input_folder, root / "output")
            rows = {row["case_id"]: row for row in read_manifest(prepared)}
            self.assertEqual(rows["EXACT_Case_Name"]["ready_for_mask_generation"], "1")
            self.assertEqual(rows["Empty_Case"]["ready_for_mask_generation"], "0")
            initial = Path(prepared["manifest_path"]).parent
            batch_folder = initial / "batch_0"
            case = batch_folder / "EXACT_Case_Name"
            cta = case / "Preproc" / "OriData" / "CTA.nii.gz"
            before = cta.read_bytes()
            page = QUiLoader().load(str(GUI_ROOT / "ui" / "BatchPreProcessing.ui"))
            self.assertIsNotNone(page)
            self.addCleanup(page.deleteLater)
            page.LoadFolderPath_Txt_BPP.setPlainText(str(batch_folder))
            page.ManifestPath_Txt_BPP.setPlainText(prepared["manifest_path"])
            # These stage choices deliberately only exercise discovery and paths;
            # running masks remains a separate user action on this existing page.
            for checkbox in page.findChildren(QCheckBox):
                checkbox.setChecked(False)
            controller = batch.BatchCoronary(UI=page)
            snapshots = []
            store_paths = controller.StoreListInformation

            def capture_paths():
                store_paths()
                snapshots.append({
                    "cases": list(controller.DCMDirList),
                    "ori_data": [str(Path(path)) for path in controller.OriDataPathList],
                    "manifest": controller.ManifestPath,
                    "convert": controller.D2NFlag,
                    "copy": controller.CopyCTAFlag,
                })

            with mock.patch.object(controller, "StoreListInformation", side_effect=capture_paths), \
                    mock.patch.object(batch.os, "system", return_value=0), \
                    mock.patch.object(subprocess, "Popen", side_effect=AssertionError("Unexpected EXE")), \
                    contextlib.redirect_stdout(io.StringIO()):
                controller.mainFunction()
            self.assertEqual(snapshots, [{
                "cases": [str(case)], "ori_data": [str(cta.parent)],
                "manifest": prepared["manifest_path"], "convert": False, "copy": False,
            }])
            self.assertEqual(cta.read_bytes(), before)
            np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(cta))),
                                          source["values"])


if __name__ == "__main__":
    unittest.main()
