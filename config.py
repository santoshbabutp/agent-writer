"""Central configuration for Agent Writer."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "character_model"
DATA_DIR = BASE_DIR / "data"
SAVED_DRAWINGS_DIR = BASE_DIR / "saved_drawings"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "airwrite.db"

ONNX_MODEL_PATH = MODEL_DIR / "airwrite_cnn.onnx"
PT_MODEL_PATH = MODEL_DIR / "airwrite_cnn.pt"
CLASSES_PATH = MODEL_DIR / "classes.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
HAND_LANDMARKER_TASK_PATH = BASE_DIR / "models" / "hand_landmarker.task"

# Ensure runtime directories exist
for _dir in (MODEL_DIR, DATA_DIR, SAVED_DRAWINGS_DIR, DATABASE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Flask Server Settings
# ---------------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 5000
DEBUG = False
MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB upload limit

# ---------------------------------------------------------------------------
# Camera & MediaPipe Settings
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_FPS = 30
JPEG_QUALITY = 80

MP_MAX_NUM_HANDS = 1
MP_MIN_DETECTION_CONFIDENCE = 0.50
MP_MIN_PRESENCE_CONFIDENCE = 0.50
MP_MIN_TRACKING_CONFIDENCE = 0.45
MP_LOW_LIGHT_THRESHOLD = 55       # Mean frame brightness below which auto-boost runs

# ---------------------------------------------------------------------------
# Air Writing Canvas Settings
# ---------------------------------------------------------------------------
CANVAS_WIDTH = 640
CANVAS_HEIGHT = 480
DEFAULT_BRUSH_COLOR = "#2563eb"  # Classic pen blue
DEFAULT_BRUSH_THICKNESS = 10
MIN_BRUSH_THICKNESS = 2
MAX_BRUSH_THICKNESS = 36
ERASER_THICKNESS_MULTIPLIER = 3.0
MAX_UNDO_HISTORY = 30

# Exponential moving average smoothing for fingertip drawing (0 = frozen, 1 = raw)
DRAW_SMOOTHING_ALPHA = 0.52
# Minimum pixel jump to ignore jitter
DRAW_MIN_DISTANCE = 2
# Maximum pixel jump allowed before splitting a stroke (avoids accidental streaks)
DRAW_MAX_JUMP = 135

PALETTE_COLORS = [
    {"name": "Blue", "hex": "#2563eb"},
    {"name": "Black", "hex": "#1e293b"},
    {"name": "Red", "hex": "#dc2626"},
    {"name": "Green", "hex": "#16a34a"},
    {"name": "Orange", "hex": "#ea580c"},
    {"name": "Purple", "hex": "#7c3aed"},
]

# ---------------------------------------------------------------------------
# Gesture Stabilization Settings
# ---------------------------------------------------------------------------
GESTURE_HISTORY_SIZE = 5          # Frames used for majority voting
GESTURE_MIN_CONSENSUS = 3         # Votes needed to switch gesture
GESTURE_NONE_GRACE_FRAMES = 3     # Ignore brief 1-2 frame motion-blur hand drops
FIST_CLEAR_HOLD_SECONDS = 1.6     # Hold fist to trigger clear canvas
FIST_TOGGLE_COOLDOWN = 1.5        # Cooldown for toggling Air Mouse with fist
AUTO_PREDICT_DELAY_SECONDS = 1.15 # Pause after writing to auto-recognize character

# ---------------------------------------------------------------------------
# Character Recognition Settings (62 classes: 0-9 + A-Z + a-z)
# ---------------------------------------------------------------------------
CHARACTER_CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
MODEL_INPUT_SIZE = 28
MIN_CANVAS_INK_PIXELS = 40        # Reject nearly blank canvas before predicting
TOP_K_PREDICTIONS = 5

# ---------------------------------------------------------------------------
# Air Mouse Settings
# ---------------------------------------------------------------------------
MOUSE_ACTIVE_MARGIN = 0.14        # Inner frame margin mapped to full screen edges
MOUSE_DEFAULT_SENSITIVITY = 1.25  # Sensitivity multiplier (0.5 - 2.5)
MOUSE_DEFAULT_SMOOTHING = 0.28    # EMA smoothing factor (0.08 smooth - 0.8 snappy)
MOUSE_PINCH_THRESHOLD = 0.048     # Normalized thumb-index distance for click/pinch
MOUSE_PINCH_RELEASE_THRESHOLD = 0.068  # Hysteresis release threshold
MOUSE_CLICK_COOLDOWN = 0.45       # Seconds between discrete clicks
MOUSE_RIGHT_CLICK_COOLDOWN = 0.85 # Seconds between right clicks
MOUSE_DRAG_HOLD_SECONDS = 0.30    # Pinch hold time before starting drag
MOUSE_MAX_JUMP_NORM = 0.35        # Ignore sudden landmark jumps across frame
MOUSE_FAILSAFE = True             # PyAutoGUI corner failsafe

