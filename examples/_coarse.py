"""Coarse class tables shared by the label examples."""

# Rellis-3D ontology id -> coarse class (0 void, 1 ground, 2 vegetation,
# 3 obstacle, 4 sky).  Ids follow the official ontology.csv (22 ids in 0..34).
RELLIS_COARSE = {
    0: 0,                                      # void
    1: 1, 3: 1, 10: 1, 23: 1, 31: 1, 33: 1,   # dirt, grass, asphalt, concrete, puddle, mud
    29: 1, 30: 1,                              # uphill, downhill (sloped terrain)
    4: 2, 19: 2,                               # tree, bush
    5: 3, 6: 3, 8: 3, 9: 3, 12: 3, 15: 3,      # pole, water, vehicle, object, building, log
    17: 3, 18: 3, 27: 3, 34: 3,                # person, fence, barrier, rubble
    7: 4,                                      # sky
}

# SemanticKITTI id -> coarse class (0 void, 1 ground, 2 vegetation,
# 3 obstacle); there is no sky.  Ids follow semantic-kitti.yaml, including
# the moving-* classes (252-259).
SEMANTIC_KITTI_COARSE = {
    0: 0, 1: 0,                                # unlabeled, outlier
    40: 1, 44: 1, 48: 1, 49: 1, 60: 1, 72: 1,  # road, parking, sidewalk, other-ground, lane-marking, terrain
    70: 2, 71: 2,                              # vegetation, trunk
    10: 3, 11: 3, 13: 3, 15: 3, 16: 3, 18: 3, 20: 3,   # car ... other-vehicle
    30: 3, 31: 3, 32: 3,                       # person, bicyclist, motorcyclist
    50: 3, 51: 3, 52: 3, 80: 3, 81: 3, 99: 3,  # building, fence, other-structure, pole, traffic-sign, other-object
    252: 3, 253: 3, 254: 3, 255: 3, 256: 3, 257: 3, 258: 3, 259: 3,   # moving-*
}
