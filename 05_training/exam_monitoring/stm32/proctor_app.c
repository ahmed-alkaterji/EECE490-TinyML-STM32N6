/**
 * proctor_app.c - see proctor_app.h
 */
#include "proctor_app.h"

#include <math.h>
#include <string.h>

#define CAND_MAX 256

static const char *k_alert_names[ALERT_COUNT] = {
  "PHONE", "FORBIDDEN_OBJECT", "MULTI_PERSON", "NO_FACE", "LOOK_AWAY", "LOOK_DOWN", "CAMERA_TAMPER"};
static const char *k_class_names[PC_DET_NUM_CLASSES] = {
  "person", "face", "phone", "headphones", "book", "screen"};

const char *proctor_alert_name(int a) { return (a >= 0 && a < ALERT_COUNT) ? k_alert_names[a] : "?"; }
const char *proctor_class_name(int c) { return (c >= 0 && c < PC_DET_NUM_CLASSES) ? k_class_names[c] : "?"; }

void proctor_default_cfg(proctor_cfg_t *c)
{
  memset(c, 0, sizeof(*c));
  /* = config.yaml -> rules */
  c->det_conf = 0.35f;  c->nms_iou = 0.50f;
  /* tuned on the held-out MSU OEP videos (10_tune_rules.py), exam on the computer screen */
  c->phone_conf = 0.65f; c->object_conf = 0.60f;
  c->phone_forbidden = 1; c->headphones_forbidden = 1; c->screen_forbidden = 1;
  c->book_forbidden = 1;               /* set 0 for open-book exams */
  c->max_persons = 1;
  c->yaw_thresh_deg = 30.0f; c->pitch_thresh_deg = 15.0f; c->pitch_up_sign = 1.0f;
  c->look_down_enabled = 1;            /* exam on the screen: looking down = reading notes */
  c->look_up_enabled = 0;
  c->tamper_dark = 18.0f; c->tamper_flat = 6.0f; c->tamper_moved = 120.0f;
  c->calib_ms = 3000; c->clear_ms = 1000;
  c->hold_ms[ALERT_PHONE] = 400;
  c->hold_ms[ALERT_FORBIDDEN_OBJECT] = 1000;
  c->hold_ms[ALERT_MULTI_PERSON] = 600;
  c->hold_ms[ALERT_NO_FACE] = 1000;
  c->hold_ms[ALERT_LOOK_AWAY] = 2000;
  c->hold_ms[ALERT_LOOK_DOWN] = 4000;
  c->hold_ms[ALERT_CAMERA_TAMPER] = 4000;
}

void proctor_make_thumb(const uint8_t *rgb, int w, int h, int stride, uint8_t *thumb)
{
  for (int ty = 0; ty < PC_THUMB; ty++) {
    int y0 = ty * h / PC_THUMB, y1 = (ty + 1) * h / PC_THUMB;
    for (int tx = 0; tx < PC_THUMB; tx++) {
      int x0 = tx * w / PC_THUMB, x1 = (tx + 1) * w / PC_THUMB;
      uint32_t acc = 0, n = 0;
      for (int y = y0; y < y1; y += 2) {               /* every 2nd pixel is plenty */
        const uint8_t *p = rgb + (size_t)y * stride + x0 * 3;
        for (int x = x0; x < x1; x += 2, p += 6) {
          acc += (77u * p[0] + 150u * p[1] + 29u * p[2]) >> 8;   /* BT.601 luma */
          n++;
        }
      }
      thumb[ty * PC_THUMB + tx] = (uint8_t)(n ? acc / n : 0);
    }
  }
}

void proctor_init(proctor_state_t *st, const proctor_cfg_t *cfg)
{
  memset(st, 0, sizeof(*st));
  st->cfg = *cfg;
}

/* ------------------------------------------------------------------------------ YOLO */
static float iou_f(const proctor_det_t *a, const proctor_det_t *b)
{
  float xx1 = fmaxf(a->x0, b->x0), yy1 = fmaxf(a->y0, b->y0);
  float xx2 = fminf(a->x1, b->x1), yy2 = fminf(a->y1, b->y1);
  float w = fmaxf(0.f, xx2 - xx1), h = fmaxf(0.f, yy2 - yy1);
  float inter = w * h;
  float ua = (a->x1 - a->x0) * (a->y1 - a->y0) + (b->x1 - b->x0) * (b->y1 - b->y0) - inter;
  return ua > 0.f ? inter / ua : 0.f;
}

int yolo_decode(const float *out, int na, int nc, float imgsz, float conf, float iou,
                proctor_det_t *dets, int max_dets)
{
  static proctor_det_t cand[CAND_MAX];
  int nc_ = 0;

  /* detect normalised coordinates (TFLite export) by looking at the w channel */
  float maxv = 0.f;
  for (int a = 0; a < na; a++) maxv = fmaxf(maxv, out[2 * na + a]);
  const float k = (maxv <= 2.0f) ? imgsz : 1.0f;

  for (int a = 0; a < na; a++) {
    int best = 0; float bs = out[4 * na + a];
    for (int c = 1; c < nc; c++) {
      float s = out[(4 + c) * na + a];
      if (s > bs) { bs = s; best = c; }
    }
    if (bs < conf) continue;
    proctor_det_t d;
    float cx = out[a] * k, cy = out[na + a] * k, w = out[2 * na + a] * k, h = out[3 * na + a] * k;
    d.x0 = cx - 0.5f * w; d.y0 = cy - 0.5f * h; d.x1 = cx + 0.5f * w; d.y1 = cy + 0.5f * h;
    d.score = bs; d.cls = best;
    if (nc_ < CAND_MAX) {
      cand[nc_++] = d;
    } else {                                   /* keep the CAND_MAX best */
      int mi = 0;
      for (int i = 1; i < CAND_MAX; i++) if (cand[i].score < cand[mi].score) mi = i;
      if (d.score > cand[mi].score) cand[mi] = d;
    }
  }
  /* sort by score (insertion sort, n <= 256) */
  for (int i = 1; i < nc_; i++) {
    proctor_det_t t = cand[i]; int j = i - 1;
    while (j >= 0 && cand[j].score < t.score) { cand[j + 1] = cand[j]; j--; }
    cand[j + 1] = t;
  }
  /* class-aware NMS */
  int n = 0;
  for (int i = 0; i < nc_ && n < max_dets; i++) {
    int keep = 1;
    for (int j = 0; j < n; j++)
      if (dets[j].cls == cand[i].cls && iou_f(&dets[j], &cand[i]) > iou) { keep = 0; break; }
    if (keep) dets[n++] = cand[i];
  }
  return n;
}

int proctor_main_face(const proctor_det_t *d, int n)
{
  int bi = -1; float ba = 0.f;
  for (int i = 0; i < n; i++) {
    if (d[i].cls != PC_FACE) continue;
    float a = (d[i].x1 - d[i].x0) * (d[i].y1 - d[i].y0);
    if (a > ba) { ba = a; bi = i; }
  }
  return bi;
}

/* ------------------------------------------------------------------------------ crop */
void face_crop_rgb888(const uint8_t *src, int sw, int sh, int stride,
                      const proctor_det_t *b, float scale, uint8_t *dst, int ds)
{
  float cx = 0.5f * (b->x0 + b->x1), cy = 0.5f * (b->y0 + b->y1);
  float side = fmaxf(b->x1 - b->x0, b->y1 - b->y0) * scale;
  float step = side / (float)ds;
  float ox = cx - 0.5f * side, oy = cy - 0.5f * side;
  for (int y = 0; y < ds; y++) {
    int sy = (int)floorf(oy + (y + 0.5f) * step);
    uint8_t *drow = dst + (size_t)y * ds * 3;
    for (int x = 0; x < ds; x++) {
      int sx = (int)floorf(ox + (x + 0.5f) * step);
      uint8_t *p = drow + x * 3;
      if (sx < 0 || sy < 0 || sx >= sw || sy >= sh) { p[0] = p[1] = p[2] = 0; continue; }
      const uint8_t *s = src + (size_t)sy * stride + sx * 3;
      p[0] = s[0]; p[1] = s[1]; p[2] = s[2];
    }
  }
}

/* ------------------------------------------------------------------------------ pose */
void headpose_decode(const float *lg, int bins, float bw, head_pose_t *o)
{
  float res[3];
  for (int k = 0; k < 3; k++) {
    const float *l = lg + k * bins;
    float m = l[0];
    for (int i = 1; i < bins; i++) m = fmaxf(m, l[i]);
    float sum = 0.f, acc = 0.f;
    for (int i = 0; i < bins; i++) {
      float e = expf(l[i] - m);
      sum += e;
      acc += e * ((i + 0.5f) * bw - 0.5f * bins * bw);
    }
    res[k] = acc / sum;
  }
  o->yaw = res[0]; o->pitch = res[1]; o->roll = res[2];
}

/* ------------------------------------------------------------------------------ rules */
static int step(proctor_state_t *st, int a, int cond, uint32_t now)
{
  proctor_timer_t *t = &st->t[a];
  if (cond) {
    if (!t->cond_prev) { t->true_since = now; t->cond_prev = 1; }
    if (!t->active && (now - t->true_since) >= st->cfg.hold_ms[a]) {
      t->active = 1; t->count++;
      return 1;
    }
  } else {
    if (t->cond_prev) { t->false_since = now; t->cond_prev = 0; }
    if (t->active && (now - t->false_since) >= st->cfg.clear_ms) t->active = 0;
  }
  return 0;
}

uint32_t proctor_update(proctor_state_t *st, const proctor_det_t *d, int n,
                        const head_pose_t *pose, const uint8_t *thumb,
                        uint32_t now, uint32_t *new_events)
{
  const proctor_cfg_t *c = &st->cfg;
  int n_face = 0, n_person = 0, phone = 0, obj = 0;
  for (int i = 0; i < n; i++) {
    switch (d[i].cls) {
      case PC_FACE:       n_face   += d[i].score >= c->det_conf; break;
      case PC_PERSON:     n_person += d[i].score >= c->det_conf; break;
      case PC_PHONE:      phone |= d[i].score >= c->phone_conf; break;
      case PC_HEADPHONES: obj |= c->headphones_forbidden && d[i].score >= c->object_conf; break;
      case PC_BOOK:       obj |= c->book_forbidden && d[i].score >= c->object_conf; break;
      case PC_SCREEN:     obj |= c->screen_forbidden && d[i].score >= c->object_conf; break;
      default: break;
    }
  }

  /* baseline calibration: mean pose during the first calib_ms with a face */
  if (pose && !st->calibrated) {
    if (!st->calib_started) { st->calib_started = 1; st->calib_t0 = now; }
    st->calib_yaw += pose->yaw; st->calib_pitch += pose->pitch; st->calib_n++;
    if ((now - st->calib_t0) >= c->calib_ms && st->calib_n >= 10) {
      st->yaw0 = st->calib_yaw / st->calib_n;
      st->pitch0 = st->calib_pitch / st->calib_n;
      st->calibrated = 1;
      if (thumb) { memcpy(st->ref_thumb, thumb, sizeof(st->ref_thumb)); st->has_ref = 1; }
    }
  }
  int away = 0, down = 0;
  if (pose && st->calibrated) {
    float dp = (pose->pitch - st->pitch0) * c->pitch_up_sign;
    away = fabsf(pose->yaw - st->yaw0) > c->yaw_thresh_deg;
    away |= c->look_up_enabled && dp > c->pitch_thresh_deg;
    down = c->look_down_enabled && dp < -c->pitch_thresh_deg;
  }

  int tamper = 0;
  if (thumb) {
    const int N = PC_THUMB * PC_THUMB;
    float sum = 0.f, sq = 0.f, diff = 0.f;
    for (int i = 0; i < N; i++) {
      float v = thumb[i];
      sum += v; sq += v * v;
      if (st->has_ref) diff += fabsf(v - (float)st->ref_thumb[i]);
    }
    float mean = sum / N, var = sq / N - mean * mean;
    float sd = sqrtf(var > 0.f ? var : 0.f);
    tamper = mean < c->tamper_dark || sd < c->tamper_flat ||
             (st->has_ref && diff / N > c->tamper_moved);
  }

  int many = (n_face > n_person ? n_face : n_person) > c->max_persons;
  int conds[ALERT_COUNT] = {phone && c->phone_forbidden, obj, many, n_face == 0, away, down, tamper};

  uint32_t active = 0, ev = 0;
  for (int a = 0; a < ALERT_COUNT; a++) {
    if (step(st, a, conds[a], now)) ev |= 1u << a;
    if (st->t[a].active) active |= 1u << a;
  }
  if (new_events) *new_events = ev;
  return active;
}

/* ==============================================================================
 * Integration sketch (inside the NN thread of the ST x-cube-n6-ai application).
 * Names of the generated network buffers depend on the --name you gave stedgeai.
 * ==============================================================================
 *
 *   static proctor_state_t g_proctor;
 *   proctor_cfg_t cfg; proctor_default_cfg(&cfg); proctor_init(&g_proctor, &cfg);
 *
 *   for (;;) {
 *     // 1. camera pipe 2 already wrote a 320x320 RGB888 frame into nn_in (detector input)
 *     run_network(&detector_instance);                      // LL_ATON_RT_Main / ST helper
 *     proctor_det_t dets[PC_MAX_DETS];
 *     int n = yolo_decode(det_out_f32, PC_DET_NUM_ANCHORS, PC_DET_NUM_CLASSES, PC_DET_IMGSZ,
 *                         cfg.det_conf, cfg.nms_iou, dets, PC_MAX_DETS);
 *
 *     head_pose_t pose, *pp = NULL;
 *     int f = proctor_main_face(dets, n);
 *     if (f >= 0) {
 *       face_crop_rgb888(nn_in, PC_DET_IMGSZ, PC_DET_IMGSZ, PC_DET_IMGSZ * 3, &dets[f],
 *                        PC_HP_CROP_SCALE, hp_in, PC_HP_IMGSZ);
 *       SCB_CleanDCache_by_Addr(hp_in, PC_HP_IMGSZ * PC_HP_IMGSZ * 3);   // NPU reads memory
 *       run_network(&headpose_instance);
 *       SCB_InvalidateDCache_by_Addr(hp_out_f32, 3 * PC_HP_NUM_BINS * 4);
 *       headpose_decode(hp_out_f32, PC_HP_NUM_BINS, PC_HP_BIN_WIDTH, &pose); pp = &pose;
 *     }
 *     static uint8_t thumb[PC_THUMB * PC_THUMB];
 *     proctor_make_thumb(nn_in, PC_DET_IMGSZ, PC_DET_IMGSZ, PC_DET_IMGSZ * 3, thumb);
 *     uint32_t ev, act = proctor_update(&g_proctor, dets, n, pp, thumb, HAL_GetTick(), &ev);
 *     for (int a = 0; a < ALERT_COUNT; a++)
 *       if (ev & (1u << a)) printf("[%lu] ALERT %s\r\n", HAL_GetTick(), proctor_alert_name(a));
 *     // draw boxes + act on the LCD, toggle the red LED if act != 0
 *   }
 */
