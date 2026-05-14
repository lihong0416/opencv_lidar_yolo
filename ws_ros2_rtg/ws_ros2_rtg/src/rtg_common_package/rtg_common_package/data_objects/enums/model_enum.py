from enum import Enum


class ModelEnum(str, Enum):
    GANTRY_COLLISION_SEG = "gantry_collision_seg"
    GANTRY_SIDE_TRUCK_SEG = "gantry_side_truck_seg"
    PERSON_CLASSIFY = "person_classify"
    PERSON_HIGHVIEW = "person_highview"
    CNTR_CORNER_KPTS = "cntr_corner_kpts"
    CNTR_LOCKS_DET = "cntr_locks_det"
    SIDE_SAFE_DET = "side_safe_det"
    PERSON_LOWVIEW = "person_lowview"
    GANTRY_COLLISION = "gantry_collision"
    BOX_LINE_DET = "box_line_det"
    TRUCK_GUIDE_C89 = "truck_guide_C89"
    SIDE_CABIN_DET = "side_cabin_det"
    FYADAOBAN_DET = "fyadaoban_det"
    TRUCK_CLS = "truck_cls"
    TRUCK_DETECT_C22 = "truck_detect_C22"
    SIDE_TRUCK_LIFT_DET = "side_truck_lift_det"