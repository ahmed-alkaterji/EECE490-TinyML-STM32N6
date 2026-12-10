/**
 * proctor_app.h - Exam proctoring logic for STM32N6570-DK (Neural-ART NPU)
 *
 * Plain C99, no HAL dependency: drop it into the ST "STM32N6 Getting Started" / x-cube-n6-ai
 * application next to the generated network code and call it from the NN thread.
 *
 *   camera frame --> detector_int8 (320x320 uint8)  --> yolo_decode()        --> dets[]
 *                    largest face --> face_crop_rgb888() (128x128, 1.35x box)
 *                    --> headpose_int8 --> headpose_decode()                  --> yaw/pitch/roll
 *                    proctor_update(dets, pose, now_ms)                       --> alert bitmask
 *
 * Mirrors proctor_common.py (yolo_decode, face_crop, headpose_decode, ProctorRules).
 */
#ifndef PROCTOR_APP_H
#define PROCTOR_APP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- model constants (must match config.yaml) --------------------------------------- */
#define PC_DET_IMGSZ        320
#define PC_DET_NUM_CLASSES  6
#define PC_DET_NUM_ANCHORS  2100     /* (320/8)^2 + (320/16)^2 + (320/32)^2 */
#define PC_HP_IMGSZ         128
#define PC_HP_NUM_BINS      66
#define PC_HP_BIN_WIDTH     3.0f
#define PC_HP_CROP_SCALE    1.35f
#define PC_MAX_DETS         30

#define PC_THUMB            32       /* 32x32 grey thumbnail for camera-tamper checks */

typedef enum { PC_PERSON = 0, PC_FACE, PC_PHONE, PC_HEADPHONES, PC_BOOK, PC_SCREEN } proctor_class_t;

typedef enum {
  ALERT_PHONE = 0,
  ALERT_FORBIDDEN_OBJECT,
  ALERT_MULTI_PERSON,
  ALERT_NO_FACE,
  ALERT_LOOK_AWAY,
  ALERT_LOOK_DOWN,
  ALERT_CAMERA_TAMPER,
  ALERT_COUNT
} proctor_alert_t;

typedef struct { float x0, y0, x1, y1, score; int cls; } proctor_det_t;   /* NN-input pixels */
typedef struct { float yaw, pitch, roll; } head_pose_t;                    /* degrees */

typedef struct {
  float det_conf, nms_iou, phone_conf, object_conf;
  uint8_t phone_forbidden, headphones_forbidden, book_forbidden, screen_forbidden;
  uint8_t max_persons;
  float yaw_thresh_deg, pitch_thresh_deg, pitch_up_sign;
  uint8_t look_down_enabled, look_up_enabled;
  float tamper_dark, tamper_flat, tamper_moved;
  uint32_t calib_ms, clear_ms;
  uint32_t hold_ms[ALERT_COUNT];
} proctor_cfg_t;

typedef struct {
  uint32_t true_since, false_since;
  uint8_t cond_prev, active;
  uint32_t count;
} proctor_timer_t;

typedef struct {
  proctor_cfg_t cfg;
  proctor_timer_t t[ALERT_COUNT];
  uint8_t calibrated, calib_started, has_ref;
  uint32_t calib_t0, calib_n;
  float calib_yaw, calib_pitch, yaw0, pitch0;
  uint8_t ref_thumb[PC_THUMB * PC_THUMB];
} proctor_state_t;

void proctor_default_cfg(proctor_cfg_t *cfg);
void proctor_init(proctor_state_t *st, const proctor_cfg_t *cfg);

/** Decode YOLOv8 float output laid out (4+nc, N) channel-first: cx,cy,w,h then class scores.
 *  Coordinates may be normalised (0..1) or pixels; both handled. Returns number of dets. */
int yolo_decode(const float *out, int num_anchors, int num_classes, float imgsz,
                float conf, float iou, proctor_det_t *dets, int max_dets);

/** Index of the largest face in dets, -1 if none. */
int proctor_main_face(const proctor_det_t *dets, int n);

/** Square crop of side scale*max(w,h) around box, bilinear-free nearest resize, zero padding.
 *  src: RGB888 image (the detector input, sw x sh, stride in bytes). dst: dsize x dsize x 3. */
void face_crop_rgb888(const uint8_t *src, int sw, int sh, int stride,
                      const proctor_det_t *box, float scale, uint8_t *dst, int dsize);

/** logits [yaw|pitch|roll] x bins -> angles (softmax expectation of bin centres). */
void headpose_decode(const float *logits, int bins, float bin_w, head_pose_t *out);

/** 32x32 grey thumbnail (area average) of an RGB888 image, for camera-tamper checks. */
void proctor_make_thumb(const uint8_t *rgb, int w, int h, int stride, uint8_t *thumb);

/** Advance the rule engine. pose == NULL when no face; thumb == NULL disables tamper check.
 *  Returns active-alert bitmask; *new_events (optional) gets alerts raised on this call. */
uint32_t proctor_update(proctor_state_t *st, const proctor_det_t *dets, int n,
                        const head_pose_t *pose, const uint8_t *thumb,
                        uint32_t now_ms, uint32_t *new_events);

const char *proctor_alert_name(int alert);
const char *proctor_class_name(int cls);

#ifdef __cplusplus
}
#endif
#endif /* PROCTOR_APP_H */
