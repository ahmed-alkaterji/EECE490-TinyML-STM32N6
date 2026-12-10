 /**
 ******************************************************************************
 * @file    app_config.h
 * @author  GPM Application Team
 *
 ******************************************************************************
 * @attention
 *
 * Copyright (c) 2023 STMicroelectronics.
 * All rights reserved.
 *
 * This software is licensed under terms that can be found in the LICENSE file
 * in the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *
 ******************************************************************************
 */

#ifndef APP_CONFIG
#define APP_CONFIG

#include "arm_math.h"

#define USE_DCACHE

/*Defines: CMW_MIRRORFLIP_NONE; CMW_MIRRORFLIP_FLIP; CMW_MIRRORFLIP_MIRROR; CMW_MIRRORFLIP_FLIP_MIRROR;*/
#define CAMERA_FLIP CMW_MIRRORFLIP_NONE

#define ASPECT_RATIO_CROP       (1) /* Crop both pipes to nn input aspect ratio; Original aspect ratio kept */
#define ASPECT_RATIO_FIT        (2) /* Resize both pipe to NN input aspect ratio; Original aspect ratio not kept */
#define ASPECT_RATIO_FULLSCREEN (3) /* Resize camera image to NN input size and display a maximized image. See Doc/Build-Options.md#aspect-ratio-mode */
#define ASPECT_RATIO_MODE ASPECT_RATIO_CROP

/* Model Related Info */
/* Exam proctor detector: YOLOv8n 320x320, uint8 input, float32 output (1 x 10 x 2100),
   rows = cx, cy, w, h (normalised 0..1) then 6 class scores. */
#define POSTPROCESS_TYPE    POSTPROCESS_OD_YOLO_V8_UF

#define COLOR_BGR (0)
#define COLOR_RGB (1)
#define COLOR_MODE    COLOR_RGB

/* Classes (same order as training: exam_proctor_n6/config.yaml -> detector.classes) */
#define NB_CLASSES   (6)
#define CLASSES_TABLE const char* classes_table[NB_CLASSES] = {\
   "person", "face", "phone", "headphones", "book", "screen"}\

/* Postprocessing YOLOv8 configuration */
#define AI_OD_YOLOV8_PP_TOTAL_BOXES       (2100)   /* 40*40 + 20*20 + 10*10 for a 320 input */
#define AI_OD_YOLOV8_PP_NB_CLASSES        (6)
#define AI_OD_YOLOV8_PP_IOU_THRESHOLD     (0.5)
#define AI_OD_YOLOV8_PP_CONF_THRESHOLD    (0.35)
#define AI_OD_YOLOV8_PP_MAX_BOXES_LIMIT   (20)

/* Display */
#define WELCOME_MSG_1         "EECE 490 exam proctor: YOLOv8n 320 int8"
#define WELCOME_MSG_2         "person face phone headphones book screen"

#endif
