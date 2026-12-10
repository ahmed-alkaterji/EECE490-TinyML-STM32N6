# Exam Proctor: TinyML on the STM32N6570-DK (Neural-ART NPU)

**Scenario:** one examinee sits in front of the board's camera, and their **face and desk must
stay visible for the whole exam**. Two int8 networks run on the STM32N6 NPU, and a rule engine
raises these alerts:

| Alert | Trigger (debounced) |
|-------|---------------------|
| `PHONE` | a phone visible (in hand, on desk, at the ear) ≥ 0.5 s |
| `FORBIDDEN_OBJECT` | headphones/earbuds, a second screen (laptop/tablet/monitor), or a book/notes in closed-book mode, ≥ 1 s |
| `MULTI_PERSON` | more than one face or person ≥ 1.5 s |
| `NO_FACE` | examinee left or hid their face ≥ 2 s |
| `LOOK_AWAY` | head turned sideways > 30°, or looking up, compared with the calibrated pose ≥ 2 s |
| `LOOK_DOWN` | off by default, because looking at the paper is normal |
| `CAMERA_TAMPER` | lens covered, lights off, or camera moved after calibration ≥ 2 s |

```
camera ─► centre crop 320×320 ─► [ YOLOv8n int8 ] ─► person/face/phone/headphones/book/screen
                 │                      │ largest face → crop 1.35× → 128×128
                 │                      ▼
                 │            [ MobileNetV2-0.75 int8 ] ─► yaw, pitch, roll
                 ▼                      ▼
          32×32 thumbnail ─────► rule engine ─► alerts (LCD / UART / LED)
```

## The dataset, and why each source is in it

There is no single public dataset that labels phones, headphones, screens, faces and people
from an exam-proctoring camera. The builder (`01_build_detection_dataset.py`) therefore
combines five sources, ordered from most to least similar to the real deployment. Every
source is cleaned the same way.

| # | Source | What it adds | Labels used | Missing labels filled by teachers |
|---|--------|--------------|-------------|-----------------------------------|
| 1 | **Roboflow Universe proctoring sets** ([Online Proctoring System](https://universe.roboflow.com/online-exam-cheating-detection-kvdul/online-proctoring-system-x27ou-e7abr), about 25k webcam images; [offline exam monitoring](https://universe.roboflow.com/cp2-sgbvv/offline-exam-monitoring)) | Real webcam views of examinees, with phones held the way cheaters hold them | phone, person (mapped by name) | face, book, screen, headphones |
| 2 | **MSU OEP: Online Exam Proctoring** ([Kaggle](https://www.kaggle.com/datasets/raajanwankhade/oep-dataset)) | Video of single examinees at a desk with a webcam, including real cheating acts. Frames every 2 s. **The held-out subjects are the end-to-end test set.** | none (video only) | all classes (SCRFD, YOLOv8x, YOLO-World) |
| 3 | **Open Images V7** | The most varied public source of phones in hands, **headphones/earbuds**, tablets and books | Mobile phone, Headphones, Tablet computer, Laptop, Computer monitor, Book | face, person, plus phone/book/screen where not labelled |
| 4 | **COCO 2017** | Labels for person/phone/book/laptop/tv that cover every instance, plus **hard negatives**: remotes, mice, cups and scissors, which look like a phone in a hand and so reduce false `PHONE` alarms | person, cell phone, book, laptop+tv→screen | face |
| 5 | **Your own recordings** (`08_autolabel_own_data.py`) | Exactly your camera position, room and lighting. **This is the biggest single gain.** | auto-labelled, then reviewed by you | none |

**Cleaning applied to every image:**
- Undecodable files are dropped and images are resized to ≤ 640 px.
- Duplicates and near-duplicates are removed with a perceptual hash. Duplicated video frames and Roboflow's augmented copies are very common, and an image found in both train and val is removed from train.
- Class synonyms are merged, for example `cellphone`, `mobile phone`, `earbuds`, `airpods`, `tablet` and `monitor`.
- Boxes are clipped to the image and tiny boxes are removed. COCO crowd images are dropped.
- **Missing labels are filled.** If an image has an unlabelled face or phone, training would teach the detector to ignore real faces and phones. Teacher models (InsightFace SCRFD, YOLOv8x and YOLO-World) add the missing boxes, but only for the classes that a source does not label completely.
- OEP and own-data videos are split **by subject or video**, so frames of one person never appear in both train and test.

**Head pose:** 300W-LP (61k faces in the TensorFlow Datasets version, yaw up to ±90°, plus
flip augmentation) is used for training. The test set is 5 % of its *identities*, never seen in
training. If you have AFLW2000-3D.zip, pass `--aflw-zip` to use it instead (its official
download link is currently offline). These are the standard benchmark pair, and this is still the best public choice. The
calibration step at the start of each exam removes any constant offset that comes from where
the camera is mounted.

### Recording protocol for your own data (do this, it matters most)

Put a phone or laptop camera **exactly where the board will sit**, framing the face and the
desk. Record 15–30 s clips with 2–4 different people, clothes, rooms and lighting conditions
(day, night, desk lamp):

1. Normal exam behaviour: writing, reading the paper, thinking, scratching the head
2. A phone in the hand, on the desk, at the ear, half hidden under the paper, and in the lap with the screen lit
3. Earbuds in one or both ears, then headphones on the head and around the neck
4. A laptop or tablet on the desk, and a book or notes on the desk
5. Looking left, right, up and behind for 3–5 s each
6. A second person walking in, standing behind, and leaning over
7. Leaving the seat, covering the camera, and turning the light off
8. **Hard negatives:** a calculator, a pen held like a phone, a wallet, a mouse, a glass of water

About 30–40 clips gives roughly 1–2k labelled frames, which is plenty. Run
`08_autolabel_own_data.py`, check `preview.jpg`, fix the labels in Roboflow or CVAT if you can,
and add the folder to `config.yaml → data.own_data_dirs`. Keep 2–3 clips that are never used for
training, as a final test with `07_demo_pc.py`.

## How to run it (Colab)

1. Replace `MyDrive/exam_proctor_n6` on Google Drive with this folder.
2. Add the Colab **Secrets** `ROBOFLOW_API_KEY`, `KAGGLE_USERNAME` and `KAGGLE_KEY`. Both
   accounts are free. Any source without a key is skipped.
3. Open `Exam_Proctor_Colab.ipynb` on a T4 GPU and run the cells in order. Section 0 is a
   10-minute quick test of every source.

| Step | Script | T4 time (approx.) |
|------|--------|-------------------|
| Build detection dataset | `01_build_detection_dataset.py` | 1–1.5 h (cached on Drive) |
| Train YOLOv8n | `03_train_detector.py` | about 2.5 h (100 epochs, resumable) |
| int8 export and mAP check | `04_export_detector.py` | 5 min |
| Head-pose dataset | `02_build_headpose_dataset.py` | 25 min |
| Train and export head pose | `05_…`, `06_…` | 45 min |
| End-to-end test on OEP held-out subjects | `09_eval_oep.py` | 10–20 min |
| Demo video | `07_demo_pc.py` | – |

All settings are in `config.yaml`: classes, sources, image caps, teacher thresholds and rules.

## Deploying on the board

See [stm32/DEPLOY_STM32N6.md](stm32/DEPLOY_STM32N6.md). `stm32/proctor_app.c` is the MCU side:
YOLO decoding with NMS, the face crop, head-pose decoding, the camera-tamper thumbnail and the
rule engine. It matches `proctor_common.py` line for line.

## Files

```
config.yaml                    all settings
proctor_common.py              pre/post-processing, PC pipeline, rule engine (reference for C)
teachers.py                    teacher models, label filling, dedupe, clean dataset writer
01_build_detection_dataset.py  Roboflow + OEP + Open Images + COCO + own data -> YOLO dataset
02_build_headpose_dataset.py   300W-LP / AFLW2000 face crops + angles
03_train_detector.py           YOLOv8n training
04_export_detector.py          int8 TFLite + float-vs-int8 mAP
05_train_headpose.py           MobileNetV2 head-pose training
06_export_headpose.py          int8 TFLite + MAE
07_demo_pc.py                  full pipeline on webcam / video with the int8 models
08_autolabel_own_data.py       your recordings -> auto-labelled YOLO dataset
09_eval_oep.py                 end-to-end test on held-out real exam videos
Exam_Proctor_Colab.ipynb       runs everything
stm32/proctor_app.[ch]         MCU code;  stm32/DEPLOY_STM32N6.md  deployment guide
```

## Limitations (for your report)

* **Gaze is not measured.** Head pose comes from the face only, so a student who moves only their eyes is not caught.
* **Earbuds are hard to see.** They are small, so detection depends a lot on camera distance. Your own recordings help most here.
* **Out-of-view cheating cannot be seen.** Some cheating (talking, a phone out of the frame) is invisible to the camera. Audio would need the board's microphone and a separate model.
* **Teacher labels are not perfect.** Their quality limits the auto-labelled data, which is why reviewing your own data is recommended.
* **Alerts need human review.** Every alert flags a moment for a human proctor to check. It is not a verdict.
