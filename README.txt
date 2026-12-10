EECE 490 - Three TinyML models on one STM32N6570-DK
=====================================================
Read EECE490_TinyML_STM32N6_Team_Report.pdf first: it is a lab manual whose
steps use the files in this folder.

Unzip to a short path with no spaces, e.g. C:\EECE490  (the report calls it PKG).

01_ready_to_flash\  pre-built files for each project (boot loader, weights, signed app)
02_models\          our trained int8 .tflite models
03_scripts\         switch_model.ps1 (flash a project), gesture laptop control + tests
04_firmware\        Developer Cloud C code + our changed firmware files, per project
05_training\        training code, notebooks and configs, per project
06_data\            coco_road6_dataset.zip (road-detection dataset, 390 MB; not on GitHub, see 06_data\README.txt)

Quick start (board: BOOT1 right, replugged):
   cd C:\EECE490\03_scripts
   powershell -ExecutionPolicy Bypass -File .\switch_model.ps1 road_detection -Fsbl
Then unplug, BOOT1 left, plug in.
