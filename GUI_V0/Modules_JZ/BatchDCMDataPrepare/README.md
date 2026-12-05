# Batch DCM Data Prepare

This page **only prepares DICOM data**. Mask generation and Filter Mask remain
in the existing **Batch Preprocessing** page, under your control. Preparation
never launches a segmentation executable or starts the next stage.

## Prepare the cohort

1. Restart HEDYS to load the preparation-only page.
2. Select **Batch DCM Data Prepare**.
3. Set input `E:\ZJ`, output `E:\ZJ_process`, batch size **100**, case limit **0** (all),
   and parallel workers **24** (the default; reduce this for a slower disk or less memory).
4. Leave **Allow re-preparation** unchecked for an ordinary resume.
5. Press **Prepare**. **Stop after active cases** finishes the cases already in
   progress and saves a resumable checkpoint.

Independent patient folders are prepared in parallel, with one ITK thread per
worker. GDCM reads are serialized because of
[reported concurrent-read failures](https://discourse.itk.org/t/more-support-for-reading-dicom-series-in-parallel-threads/4321);
hashing, array checks and NIfTI output overlap, with active conversions sharing
a memory budget of half the available RAM. The elapsed time
and estimated time remaining appear below progress. ETA is calculated from this
run's completed-case throughput; it becomes more useful after several cases and
changes with scan sizes, disk speed and resume checks. It is an estimate, not a
fixed completion promise. Starting preparation remains your choice; the page
does not start a background job when opened.

The current input contains 1,044 inferred patient folders, including grouping
folders' patients and 25 empty folders. Each exact patient-folder basename is
kept as `case_id`. Source absolute/relative paths and DICOM PatientID/PatientName
are logged separately. All cases remain in the manifest, including blocked cases.
Name collisions are reported rather than silently renamed.

Reusing the same input/output and batch size resumes preparation: verified
unchanged CTAs are retained. Batch assignments are stable; rejected cases leave
holes, so a batch can contain fewer than 100 ready cases.

The output is:

```text
E:\ZJ_process\0_Initial_Segmentation\
  BatchDCMDataPrepare_manifest.csv
  BatchDCMDataPrepare_candidates.csv
  BatchDCMDataPrepare_summary.csv
  batch_0\<exact case name>\Preproc\OriData\CTA.nii.gz
  ...
```

`ready_for_mask_generation=1` means that the selected CTA passed preparation
checks and its empty `0.dcm` discovery marker was published. Pending or rejected
cases have no marker and are excluded from Batch Preprocessing discovery.
This flag describes input validity; model accuracy is evaluated at the next stage.

## Next stage: Batch Preprocessing

After preparation, open the existing **Batch Preprocessing** page yourself:

- Working folder: `E:\ZJ_process\0_Initial_Segmentation\batch_0` (then each next batch).
- Manifest: explicitly select
  `E:\ZJ_process\0_Initial_Segmentation\BatchDCMDataPrepare_manifest.csv`.
  Do not leave this blank: the existing default names the NIFTI manifest.
- Set the existing Tenoke executable field as usual.
- Keep **Create Folders** enabled, **DCM to NIfTI** and **Copy CTA** disabled.
- Select the existing Mask Generation through Filter Mask stages, then press
  that page's Run button when you are ready. Later stages can remain unchecked.

These are already the current stage defaults. The new module does not change
BatchCoronary or its supporting controllers. It writes the same
`Preproc/OriData/CTA.nii.gz` layout and discovery marker used by NIFTI preparation.

## Conversion and selection checks

The supported layout is `input/[optional groups]/patient/study/DICOM`.
Nonempty metadata-only directories are ignored; empty patient siblings are kept.
GDCM excludes non-image DICOM objects such as ECG waveforms.

Eligible inputs are original scalar contrast CT with coronary/cardiac protocol
evidence. Scouts, calcium scoring and derived snapshots are rejected. Prefer
the latest eligible coronary study, then BestDiast, BestSyst, or another valid
phase. Finer spacing, greater coverage, SeriesNumber and UID break ties. Phase
preferences are reproducible defaults, not an anatomical-quality measurement.

Slices are sorted using ImagePositionPatient and ImageOrientationPatient.
Duplicate positions, mixed phases, inconsistent geometry, nonuniform spacing,
and shear are rejected. Actual slice positions determine separation, not
SliceThickness. GDCM decodes CT calibration; LPS reorientation and signed-int16
conversion preserve calibrated values without interpolation. Fractional or
out-of-range HU are rejected rather than rounded or clipped. There is no
unverified normalization, windowing, denoising or fixed-spacing resampling.

Writes are atomic. The NIfTI is reread and its values, physical geometry and
checksum verified before its marker is created. Source/output checksums and
Python/SimpleITK/NumPy versions are recorded. Each case is checkpointed, and a
case error does not stop other cases. Interrupted publication is recovered only
when a fresh verified conversion matches the uncheckpointed file.

DICOM text follows the declared SpecificCharacterSet, including GBK/GB18030.
Unsupported or malformed text is escaped and flagged instead of guessed.
The candidate table lists cardiac series and rejection reasons; cases with no
cardiac candidates include up to three representative rejected series. No
per-slice logs are written.

## Explicit series selection

Different PatientIDs across studies require a series override. Different
PatientIDs within the selected series remain a rejection. Choose an actual UID
from the candidate table and provide a CSV:

```csv
source_relative_path,series_uid
D-G/Exact_Folder_Name,1.2.840.example.selected.series
```

`case_id` can replace `source_relative_path`. Enable explicit re-preparation only
when intentionally replacing a previously prepared series. The previous CTA is
backed up and old downstream completion claims are invalidated. An unrelated
existing CTA is not overwritten.

## Standalone command line and tests

Preparation needs Python 3.7+, NumPy and SimpleITK; PySide2 is optional for CLI
use. The script contains its own preparation helpers and imports no project
pipeline modules. Paths are editable defaults.

```powershell
conda activate hymo
$script = 'E:\Jin\codes\Hemodynamics_Platform\GUI_V0\Modules_JZ\BatchDCMDataPrepare\BatchDCMDataPrepareMain.py'
python $script prepare --input-folder 'E:\ZJ' --output-folder 'E:\ZJ_process' --parallel-workers 24
```

For a small subset, add `--case-limit 5` or repeat `--case Exact_Folder_Name`.
For a manual series change, add `--series-overrides E:\my_choices.csv
--reprepare-changed`. Use `--parallel-workers 1` for serial preparation. The CLI
also reports elapsed time and ETA. Ctrl+C requests a stop after active cases. There are
no `run` or `all` operations and no automatic segmentation.

From `GUI_V0`, run:

```powershell
python -m unittest Modules_JZ.BatchDCMDataPrepare.test_BatchDCMDataPrepareMain Modules_JZ.BatchDCMDataPrepare.test_BatchDCMDataPrepareUI Modules_JZ.BatchNIIDataPrepare.test_BatchNIIDataPrepareMain Modules_YL.CenterlineGeneration.test_CenterlineGenerationMain Modules_YL.BatchCoronary.test_BatchCoronarySegmentation -q
```

## Methods

- [SimpleITK DICOM reader](https://simpleitk.readthedocs.io/en/master/link_DicomSeriesReader_docs.html)
- [DICOM image geometry](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)
- [DICOM CT calibration](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html)
- [SimpleITK reorientation](https://simpleitk.org/doxygen/v2_0/html/classitk_1_1simple_1_1DICOMOrientImageFilter.html)
- [DICOM character sets](https://dicom.nema.org/Medical/Dicom/current/output/chtml/part18/chapter_D.html)

LPS/int16 is this platform's empirically tested input profile. Correct conversion
cannot create coronary data in a noncoronary scan or guarantee model accuracy.
The five earlier smoke cases passed the existing downstream workflow; that is
compatibility evidence, not a guarantee of 90% success across the full cohort.
Old smoke reports/job logs are historical records, not new automatic jobs.
