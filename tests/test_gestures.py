"""Unit tests for gesture classification and stabilization."""

from vision.gestures import Gesture, GestureStabilizer, classify_gesture


def _make_hand(
    thumb_open: bool = False,
    index_open: bool = False,
    middle_open: bool = False,
    ring_open: bool = False,
    pinky_open: bool = False,
    pinch: bool = False,
) -> list[tuple[float, float, float]]:
    """Construct synthetic normalized 21-landmark hand coordinates for testing."""
    lm = [(0.5, 0.8, 0.0)] * 21
    # Wrist at (0.5, 0.85)
    lm[0] = (0.50, 0.85, 0.0)

    # MCP joints forming palm ridge around y=0.62
    lm[5] = (0.42, 0.62, 0.0)
    lm[9] = (0.50, 0.60, 0.0)
    lm[13] = (0.58, 0.62, 0.0)
    lm[17] = (0.65, 0.66, 0.0)

    # Thumb
    lm[1] = (0.42, 0.78, 0.0)
    lm[2] = (0.37, 0.71, 0.0)
    if thumb_open:
        lm[3] = (0.30, 0.65, 0.0)
        lm[4] = (0.24, 0.60, 0.0)
    else:
        lm[3] = (0.45, 0.69, 0.0)
        lm[4] = (0.50, 0.69, 0.0)

    def _finger(mcp, pip, dip, tip, x, open_flag):
        if open_flag:
            lm[pip] = (x, 0.48, 0.0)
            lm[dip] = (x, 0.36, 0.0)
            lm[tip] = (x, 0.25, 0.0)
        else:
            lm[pip] = (x, 0.63, 0.0)
            lm[dip] = (x, 0.69, 0.0)
            lm[tip] = (x, 0.72, 0.0)

    _finger(5, 6, 7, 8, 0.42, index_open)
    _finger(9, 10, 11, 12, 0.50, middle_open)
    _finger(13, 14, 15, 16, 0.58, ring_open)
    _finger(17, 18, 19, 20, 0.65, pinky_open)

    if pinch:
        # Place thumb tip right beside raised index tip
        lm[6] = (0.40, 0.52, 0.0)
        lm[7] = (0.40, 0.45, 0.0)
        lm[8] = (0.41, 0.44, 0.0)
        lm[3] = (0.38, 0.52, 0.0)
        lm[4] = (0.405, 0.445, 0.0)

    return lm


def test_index_up_draws():
    hand = _make_hand(index_open=True)
    gesture, fingers, _ = classify_gesture(hand, mode="air_write")
    assert gesture == Gesture.INDEX_UP
    assert fingers["index"] is True
    assert fingers["middle"] is False


def test_two_fingers_erases():
    hand = _make_hand(index_open=True, middle_open=True)
    gesture, _, _ = classify_gesture(hand, mode="air_write")
    assert gesture == Gesture.TWO_FINGERS


def test_open_palm_pauses():
    hand = _make_hand(thumb_open=True, index_open=True, middle_open=True, ring_open=True, pinky_open=True)
    gesture, _, _ = classify_gesture(hand, mode="air_write")
    assert gesture == Gesture.OPEN_PALM


def test_fist_detected():
    hand = _make_hand()
    gesture, _, _ = classify_gesture(hand, mode="air_write")
    assert gesture == Gesture.FIST


def test_pinch_detected_in_air_mouse_mode():
    hand = _make_hand(pinch=True)
    gesture, _, dist = classify_gesture(hand, mode="air_mouse")
    assert dist < 0.04
    assert gesture == Gesture.PINCH


def test_no_hand_returns_none():
    gesture, fingers, _ = classify_gesture(None)
    assert gesture == Gesture.NONE
    assert fingers == {}


def test_stabilizer_filters_single_frame_noise():
    stab = GestureStabilizer(history_size=5, min_consensus=3, none_grace_frames=3)
    assert stab.update(Gesture.INDEX_UP) == Gesture.NONE
    assert stab.update(Gesture.INDEX_UP) == Gesture.NONE
    assert stab.update(Gesture.INDEX_UP) == Gesture.INDEX_UP
    # One noisy frame shouldn't flip state
    assert stab.update(Gesture.TWO_FINGERS) == Gesture.INDEX_UP
    # Brief 1-2 frame motion-blur drop keeps gesture (grace frames)
    assert stab.update(Gesture.NONE) == Gesture.INDEX_UP
    assert stab.update(Gesture.NONE) == Gesture.INDEX_UP
    # Hand genuinely disappears (3rd consecutive NONE) -> resets cleanly
    assert stab.update(Gesture.NONE) == Gesture.NONE


def test_foreshortened_index_finger_still_detected():
    hand = _make_hand(index_open=True)
    # Simulate index pointing slightly toward camera: shorter projected tip->pip segment
    hand[5] = (0.42, 0.62, 0.0)
    hand[6] = (0.42, 0.50, 0.0)
    hand[7] = (0.42, 0.44, 0.0)
    hand[8] = (0.42, 0.42, 0.0)
    gesture, fingers, _ = classify_gesture(hand, mode="air_write")
    assert fingers["index"] is True
    assert gesture == Gesture.INDEX_UP


def test_tilted_hand_index_up():
    import math

    hand = _make_hand(index_open=True)
    # Rotate entire hand 35 degrees around wrist
    cx, cy = hand[0][0], hand[0][1]
    cos_a, sin_a = math.cos(math.radians(35)), math.sin(math.radians(35))
    rotated = []
    for x, y, z in hand:
        dx, dy = x - cx, y - cy
        rotated.append((cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a, z))
    gesture, fingers, _ = classify_gesture(rotated, mode="air_write")
    assert fingers["index"] is True
    assert gesture == Gesture.INDEX_UP

