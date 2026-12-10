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
/* Jihad's model was trained with the image stretched to 256x256 (model zoo "aspect_ratio: fit") */
#define ASPECT_RATIO_MODE ASPECT_RATIO_FIT

/* Model Related Info */
/* Jihad's road-object detector: ST YOLOX-nano 256x256, uint8 input, three float32 outputs
   (32x32, 16x16, 8x8 grids, 11 values per cell = 4 box + objectness + 6 classes, 1 anchor).
   int8 mAP50 33.2% on Jihad's COCO road test set. */
#define POSTPROCESS_TYPE    POSTPROCESS_OD_ST_YOLOX_UF

#define COLOR_BGR (0)
#define COLOR_RGB (1)
#define COLOR_MODE    COLOR_RGB

/* Classes: same order as training (Jihad's classes.txt / config.yaml dataset.class_names) */
#define NB_CLASSES   (6)
#define CLASSES_TABLE const char* classes_table[NB_CLASSES] = {\
   "person", "bicycle", "car", "motorcycle", "bus", "truck"}\

/* Postprocessing ST_YOLO_X configuration (ST's documented values for st_yoloxn at 256x256) */
#define AI_OD_ST_YOLOX_PP_NB_CLASSES        (6)
#define AI_OD_ST_YOLOX_PP_L_GRID_WIDTH      (32)
#define AI_OD_ST_YOLOX_PP_L_GRID_HEIGHT     (32)
#define AI_OD_ST_YOLOX_PP_L_NB_INPUT_BOXES  (AI_OD_ST_YOLOX_PP_L_GRID_WIDTH * AI_OD_ST_YOLOX_PP_L_GRID_HEIGHT)
#define AI_OD_ST_YOLOX_PP_M_GRID_WIDTH      (16)
#define AI_OD_ST_YOLOX_PP_M_GRID_HEIGHT     (16)
#define AI_OD_ST_YOLOX_PP_M_NB_INPUT_BOXES  (AI_OD_ST_YOLOX_PP_M_GRID_WIDTH * AI_OD_ST_YOLOX_PP_M_GRID_HEIGHT)
#define AI_OD_ST_YOLOX_PP_S_GRID_WIDTH      (8)
#define AI_OD_ST_YOLOX_PP_S_GRID_HEIGHT     (8)
#define AI_OD_ST_YOLOX_PP_S_NB_INPUT_BOXES  (AI_OD_ST_YOLOX_PP_S_GRID_WIDTH * AI_OD_ST_YOLOX_PP_S_GRID_HEIGHT)
#define AI_OD_ST_YOLOX_PP_NB_ANCHORS        (1)
static const float32_t AI_OD_ST_YOLOX_PP_L_ANCHORS[2*AI_OD_ST_YOLOX_PP_NB_ANCHORS] = {16.000000, 16.000000};
static const float32_t AI_OD_ST_YOLOX_PP_M_ANCHORS[2*AI_OD_ST_YOLOX_PP_NB_ANCHORS] = {8.000000, 8.000000};
static const float32_t AI_OD_ST_YOLOX_PP_S_ANCHORS[2*AI_OD_ST_YOLOX_PP_NB_ANCHORS] = {4.000000, 4.000000};
#define AI_OD_ST_YOLOX_PP_IOU_THRESHOLD      (0.5)
#define AI_OD_ST_YOLOX_PP_CONF_THRESHOLD     (0.4)    /* lower than Dani's 0.5: this model is less confident */
#define AI_OD_ST_YOLOX_PP_MAX_BOXES_LIMIT    (10)

/* Display */
#define WELCOME_MSG_1         "EECE 490 road detection (Jihad)"
#define WELCOME_MSG_2         "person bicycle car motorcycle bus truck"

#endif
