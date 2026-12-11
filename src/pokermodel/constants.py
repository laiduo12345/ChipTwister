SCHEMA_VERSION = "1.0"
FEATURE_VERSION = "nlhe-pev-features-1"
RULESET = "NLHE_STANDARD_NO_RAKE_V1"
RANGE_SEMANTICS = "FACTORIZED_PUBLIC_NO_BUNCHING_V1"
STREETS = ("PREFLOP", "FLOP", "TURN", "RIVER")
ACTION_TYPES = ("FOLD", "CHECK", "CALL", "BET", "RAISE")
EVENT_TYPES = (*ACTION_TYPES, "POST_SB", "POST_BB", "DEAL_BOARD", "REFUND")
MAX_CHIPS = 2**53 - 1
MAX_BODY_BYTES = 4 * 1024 * 1024
INPUT_NAMES = (
    "card_rank",
    "card_suit",
    "card_role",
    "card_mask",
    "ranges",
    "player_features",
    "relative_seat",
    "player_mask",
    "hero_index",
    "event_type",
    "event_street",
    "event_actor",
    "event_features",
    "event_mask",
    "global_features",
    "action_features",
    "action_mask",
)
VARIANTS = {
    "small": (256, 4, 3_149_218),
    "base": (512, 6, 6_110_882),
    "large": (768, 8, 12_748_706),
}
