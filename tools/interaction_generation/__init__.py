"""Composable M1 whole-body kinematic interaction references."""

PICK_TASKS = ("object_collection", "floor_to_table", "table_to_floor", "table_transfer", "bottle_reorientation")
CONTACT_TASKS = ("button_press", "object_push", "drawer_open", "door_open")
TASKS = ("ball_collection", *PICK_TASKS, *CONTACT_TASKS)

BOTTLE_TASKS = ("bottle_floor_to_floor", "bottle_floor_to_table",
                "bottle_table_to_floor", "bottle_table_to_table")
