"""Fixed v1 simulation and search parameters."""

# Inclusive ranges for floors, stairs, rooms per floor, people, and assisted percent,
# followed by the number of rescue crews.
TIERS = {
    "easy": ((3, 3), (2, 2), (3, 5), (40, 65), (3, 6), 1),
    "medium": ((4, 5), (2, 3), (4, 6), (65, 105), (4, 8), 2),
    "hard": ((5, 6), (3, 3), (5, 7), (105, 150), (6, 10), 3),
}
MIN_CEILING_PERCENT = 70
CORRIDOR_NODES = (3, 4)
EDGE_CAPACITY = (4, 8)
LANDING_SPACE = (8, 15)
EXIT_COUNT = (1, 2)
EXIT_CAPACITY = (5, 8)
STAIR_CAPACITY = (4, 7)
LOOP_PERCENT = 80
ROOM_WEIGHT = (0.25, 1.75)

FIRE_SPREAD = 0.09
FIRE_UP_SPREAD = 0.24
# Gas: per-round spread along a corridor or door, and along stairs with or against its drift.
GAS_SPREAD = 0.2
GAS_WITH_DRIFT = 0.5
GAS_AGAINST_DRIFT = 0.1
STAIR_BLOCK_PROBABILITY = 0.01
HALLWAY_BLOCK_PROBABILITY = 0.005
FLOOD_START = (10, 16)
FLOOD_GAP = (6, 10)
WET_ROUNDS = 3
FIRE_INJURY = 0.05
FLOOD_INJURY = 0.02

CLEAR_ROUNDS = 4
JOB_QUEUE_LIMIT = 3
OVERSEER_PERIOD = 3
SEARCH_CANDIDATES = 24
SEARCH_FUTURES = 4
