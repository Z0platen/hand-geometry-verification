"""Draw the combined hand verification preview without changing its inputs."""

from types import SimpleNamespace

import cv2
import numpy as np

from focus_view import validate_viewport
from pilot import make_preview


SAVE_BUTTON_BOUNDS = (20, 540, 340, 600)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT = (237, 240, 243)
MUTED = (167, 175, 185)
GREEN = (148, 227, 129)
AMBER = (110, 205, 250)
RED = (128, 132, 255)
PANEL = (44, 40, 37)
TRACKING_GUIDANCE = {
    "no_hand": "Show whole hand",
    "multiple_hands": "Show one hand",
    "invalid_landmarks": "Hold steady",
    "finger_out_of_frame": "Fingertips out of frame",
    "degenerate_palm": "Move closer",
    "degenerate_finger": "Open fingers",
}


def _text(canvas, value, x, y, size=0.52, color=TEXT, weight=1):
    cv2.putText(canvas, value, (x, y), FONT, size, color, weight, cv2.LINE_AA)


def _photo(canvas, image, x, y, size):
    if image is None:
        cv2.rectangle(canvas, (x, y), (x + size - 1, y + size - 1), (27, 25, 23), 1)
        return
    square = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    canvas[y:y + size, x:x + size] = cv2.cvtColor(square, cv2.COLOR_GRAY2BGR)


def _camera(canvas, frame, hands, geometry, corners, mirror=False, viewport=None,
            bounds=(20, 70, 630, 476), show_roi=True):
    height, width = frame.shape[:2]
    crop = validate_viewport(viewport, frame.shape, hands, corners) if viewport is not None else None
    if crop is None:
        left, top, right, bottom = 0, 0, width, height
    else:
        left, top, right, bottom = crop
    view_width, view_height = right - left, bottom - top
    left_bound, top_bound, right_bound, bottom_bound = bounds
    target_width, target_height = right_bound - left_bound, bottom_bound - top_bound
    factor = min(target_width / view_width, target_height / view_height)
    size = (max(1, round(view_width * factor)), max(1, round(view_height * factor)))
    interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    display_frame = cv2.resize(frame[top:bottom, left:right].copy(), size, interpolation=interpolation)
    display_hands = hands
    if crop is not None:
        display_hands = [
            [
                SimpleNamespace(x=(point.x * width - left) / view_width,
                                y=(point.y * height - top) / view_height)
                for point in hand
            ]
            for hand in hands
        ]
    annotated = make_preview(display_frame, display_hands, measurements=geometry)
    view = annotated[:size[1], :size[0]]
    if corners is not None and show_roi:
        points = (np.asarray(corners) - (left, top)) * (size[0] / view_width, size[1] / view_height)
        for index, point in enumerate(points):
            for neighbor in (points[index - 1], points[(index + 1) % len(points)]):
                start = tuple(np.rint(point).astype(int))
                end = tuple(np.rint(point + (neighbor - point) * 0.22).astype(int))
                cv2.line(view, start, end, (38, 38, 38), 3, cv2.LINE_AA)
                cv2.line(view, start, end, (209, 216, 219), 1, cv2.LINE_AA)
    if mirror:
        view = cv2.flip(view, 1)
    x = left_bound + (target_width - size[0]) // 2
    y = top_bound + (target_height - size[1]) // 2
    canvas[y:y + size[1], x:x + size[0]] = view
    return crop


def _readiness(geometry, palm, phase, hands=None):
    if phase == "remove_hand":
        return "Remove your hand", AMBER
    if hands is not None and not hands:
        return "Show whole hand", AMBER
    if hands is not None and len(hands) > 1:
        return "Show one hand", AMBER
    if geometry["status"] != "ok":
        if hands:
            return {
                "finger_out_of_frame": "Fingertips out of frame",
                "invalid_landmarks": "Hold steady",
                "degenerate_palm": "Move closer",
                "degenerate_finger": "Open fingers",
            }.get(geometry["status"], "Reposition hand"), AMBER
        return TRACKING_GUIDANCE.get(geometry["status"], "Show whole hand"), AMBER
    status = palm["status"]
    if status == "ok":
        return "Ready", GREEN
    if status == "palm_too_small":
        minimum = palm.get("minimum_roi_pixels", 64)
        native = palm.get("quality", {}).get("native_roi_pixels", 0)
        return f"Palm {native:.0f}/{minimum:g}px: move closer", AMBER
    return {
        "palm_low_contrast": "Use even lighting",
        "palm_empty_texture": "Use even lighting",
        "palm_out_of_frame": "Palm out of frame",
        "palm_degenerate_geometry": "Face palm to camera",
        "palm_invalid_landmarks": "Hold steady",
    }.get(status, "Reposition palm"), AMBER


def _tracking_label(hands):
    count = len(hands) if hands is not None else 0
    return "No hand detected" if count == 0 else ("Hand detected" if count == 1 else f"{count} hands detected")


def _palm_panel(canvas, frame, hands, geometry, palm, phase, actual, distance_cm, scale,
                show_details):
    cv2.rectangle(canvas, (650, 70), (979, 514), PANEL, -1)
    roi = palm.get("roi")
    quality = palm["quality"]
    native_pixels = quality["native_roi_pixels"]
    minimum = palm.get("minimum_roi_pixels", 64)
    if show_details:
        _text(canvas, "Raw palm crop", 673, 109, 0.47)
        _text(canvas, "Gabor response", 827, 109, 0.47)
        _photo(canvas, roi, 673, 121, 128)
        _photo(canvas, palm.get("lines"), 827, 121, 128)
        _text(canvas, f"Frame {frame.shape[1]} x {frame.shape[0]} px", 673, 281)
        _text(canvas, f"Palm {native_pixels:.0f} px  /  minimum {minimum:g} px", 673, 306)
        _text(canvas, f"Sharpness {quality['sharpness']:.1f}", 673, 331)
        _text(canvas, f"Contrast {quality['contrast']:.1f}", 673, 356)
        _text(canvas, f"Input scale {scale:g}", 673, 381)
        status_y = 414
    else:
        _text(canvas, "Palm detail", 673, 109, 0.65, weight=2)
        enhanced = None
        if roi is not None:
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(roi)
        _photo(canvas, enhanced, 705, 126, 220)
        if roi is None:
            _text(canvas, "Palm detail unavailable", 730, 240, 0.45, MUTED)
        else:
            _text(canvas, "Contrast enhanced view", 719, 371, 0.46, MUTED)
        status_y = 414
        _text(canvas, f"Palm {native_pixels:.0f} px  /  minimum {minimum:g} px",
              673, 447, 0.52, MUTED)
    status, color = _readiness(geometry, palm, phase, hands)
    _text(canvas, status, 673, status_y, 0.55, color, 1)
    if actual is not None:
        _text(canvas, f"Actual ID  {actual}", 673, 475, 0.47, MUTED)
    if distance_cm is not None:
        _text(canvas, f"Measured distance  {distance_cm:g} cm", 673, 499, 0.47, MUTED)


def _enrollment(canvas, geometry, palm, phase, count, target, show_instruction=True):
    if phase == "remove_hand":
        if show_instruction:
            _text(canvas, "Remove your hand", 20, 581, 1.0, AMBER, 2)
    else:
        ready = geometry["status"] == palm["status"] == "ok"
        left, top, right, bottom = SAVE_BUTTON_BOUNDS
        cv2.rectangle(canvas, (left, top), (right, bottom),
                      (86, 157, 64) if ready else PANEL, -1)
        _text(canvas, "SAVE SAMPLE [SPACE]", 40, 578, 0.72, TEXT if ready else MUTED, 2)
    if target > 0:
        boundaries = np.linspace(20, 620, target + 1, dtype=int)
        for index, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
            color = GREEN if index < count else (67, 65, 61)
            cv2.rectangle(canvas, (int(left), 615), (int(right) - 5, 625), color, -1)


def _verification(canvas, scores, phase, display_decision=None):
    decision = scores["modes"]["fusion"] if scores is not None else None
    if phase == "remove_hand":
        _text(canvas, "Remove your hand", 20, 581, 1.0, AMBER, 2)
    elif display_decision is not None and display_decision.get("state") == "pending":
        _text(canvas, "Hold steady", 20, 581, 1.0, AMBER, 2)
    elif display_decision is not None and display_decision.get("state") == "stable":
        accepted = display_decision.get("accepted")
        instantaneous = display_decision.get("instantaneous_accepted")
        raw_accepted = decision.get("accepted") if decision is not None else None
        if accepted is not None and accepted == instantaneous == raw_accepted:
            _text(canvas, "ACCEPT" if accepted else "REJECT", 20, 585, 1.45,
                  GREEN if accepted else RED, 2)
        else:
            _text(canvas, "Hold steady", 20, 581, 1.0, AMBER, 2)
    elif display_decision is None and (decision is None or decision["accepted"] is None):
        _text(canvas, "Waiting for a usable hand image", 20, 581, 0.77, AMBER, 2)
    elif display_decision is None:
        accepted = decision["accepted"]
        _text(canvas, "ACCEPT" if accepted else "REJECT", 20, 585, 1.45,
              GREEN if accepted else RED, 2)
    if decision is not None and decision.get("accepted") is not None:
        _text(canvas, f"Instantaneous: distance {decision['distance']:.5f} / threshold {decision['threshold']:.5f}",
              257, 577, 0.55)


def _display_guarded(scores, display_decision):
    if display_decision is None:
        return False
    state = display_decision.get("state")
    if state in ("pending", "unavailable"):
        return True
    if state == "stable":
        decision = scores["modes"]["fusion"] if scores is not None else None
        raw_accepted = decision.get("accepted") if decision is not None else None
        accepted = display_decision.get("accepted")
        return accepted is None or accepted != display_decision.get("instantaneous_accepted") or accepted != raw_accepted
    return False


def _simple_prompt(geometry, palm, scores, phase, hands, feedback, display_decision=None):
    if phase == "remove_hand" and feedback.startswith(("Saved ", "Trial ", "Trial saved")):
        return feedback, AMBER
    if feedback.startswith("Screenshot saved"):
        return "Screenshot saved", GREEN
    if feedback.startswith("Screenshot could not"):
        return "Screenshot failed · Check output folder", AMBER
    if feedback.startswith("Sample not saved"):
        return "Sample not saved · Adjust hand and lighting", AMBER
    if feedback.startswith("Wait at least one second"):
        return "Wait one second before trying again", AMBER
    if phase == "remove_hand":
        return "Remove your hand", AMBER
    if hands is not None and not hands:
        return "Show whole hand", AMBER
    if hands is not None and len(hands) > 1:
        return "Show one hand", AMBER
    geometry_status = geometry.get("status")
    geometry_prompts = {
        "finger_out_of_frame": "Keep fingertips in frame",
        "invalid_landmarks": "Hold steady",
        "degenerate_palm": "Move closer",
        "degenerate_finger": "Open fingers",
    }
    if geometry_status != "ok":
        return geometry_prompts.get(geometry_status, "Show whole hand"), AMBER
    palm_prompts = {
        "palm_too_small": "Move closer",
        "palm_low_contrast": "Use even lighting",
        "palm_empty_texture": "Use even lighting",
        "palm_out_of_frame": "Keep palm in frame",
        "palm_degenerate_geometry": "Face palm to camera",
        "palm_invalid_landmarks": "Hold steady",
    }
    if palm.get("status") != "ok":
        return palm_prompts.get(palm.get("status"), "Reposition hand"), AMBER
    if phase == "verifying" and scores is None:
        return "Waiting for a usable hand image", AMBER
    if _display_guarded(scores, display_decision):
        return "", AMBER
    return "Ready", GREEN


def _simple_result(canvas, scores, phase, display_decision=None):
    decision = scores["modes"]["fusion"] if scores is not None else None
    if phase == "remove_hand":
        return
    if display_decision is not None:
        state = display_decision.get("state")
        if state == "pending":
            _text(canvas, "Hold steady", 20, 558, 0.82, AMBER, 2)
        elif state == "stable" and display_decision.get("accepted") is not None:
            accepted = display_decision["accepted"]
            raw_accepted = decision.get("accepted") if decision is not None else None
            if accepted == display_decision.get("instantaneous_accepted") == raw_accepted:
                _text(canvas, "ACCEPT" if accepted else "REJECT", 20, 558, 1.25,
                      GREEN if accepted else RED, 2)
            else:
                _text(canvas, "Hold steady", 20, 558, 0.82, AMBER, 2)
    elif decision is not None and decision["accepted"] is not None:
        accepted = decision["accepted"]
        _text(canvas, "ACCEPT" if accepted else "REJECT", 20, 558, 1.25,
              GREEN if accepted else RED, 2)


def _feedback(canvas, feedback):
    line = ""
    y = 655
    for word in feedback[:125].split():
        candidate = f"{line} {word}".strip()
        if cv2.getTextSize(candidate, FONT, 0.52, 1)[0][0] > 950:
            _text(canvas, line, 20, y, color=AMBER)
            y += 23
            line = word
        else:
            line = candidate
    _text(canvas, line, 20, y, color=AMBER)


def render_preview(frame, hands, geometry, palm, scores, user_id, phase, count, target, feedback,
                   actual=None, distance_cm=None, scale=1.0, image_input=False,
                   show_details=False, mirror=False, viewport=None, display_decision=None):
    if image_input:
        display_decision = None
    canvas = np.full((730, 1000, 3), (29, 26, 24), dtype=np.uint8)
    enrolling = phase == "enrolling" or (phase == "remove_hand" and target > 0)
    title = "Register your hand" if enrolling else "Combined hand verification"
    _text(canvas, title, 20, 38, 0.87, weight=2)
    if show_details:
        _text(canvas, f"User  {user_id}", 650, 30, 0.49, MUTED)
        if enrolling:
            _text(canvas, f"{count} of {target} samples saved", 650, 54, 0.55)
        camera_bounds = (20, 70, 630, 476)
    else:
        profile_label = f"Profile: {user_id}"
        profile_width = cv2.getTextSize(profile_label, FONT, 0.49, 1)[0][0]
        _text(canvas, profile_label, max(20, 980 - profile_width), 38, 0.49, MUTED)
        camera_bounds = (20, 70, 980, 500)
    cv2.rectangle(canvas, (camera_bounds[0], camera_bounds[1]),
                  (camera_bounds[2] - 1, camera_bounds[3] - 1), (18, 16, 14), -1)
    display_mirror = bool(mirror and not image_input)
    display_viewport = _camera(
        canvas, frame, hands, geometry, palm.get("corners"), mirror=display_mirror,
        viewport=None if image_input else viewport, bounds=camera_bounds,
        show_roi=show_details,
    )
    if show_details:
        _palm_panel(canvas, frame, hands, geometry, palm, phase, actual, distance_cm, scale, True)
        if not image_input:
            _text(canvas, _tracking_label(hands), 20, 505, 0.48, MUTED)
            _text(canvas, "Hand focus" if display_viewport is not None else "Full view", 270, 505, 0.48, MUTED)
            _text(canvas, "Mirrored view" if display_mirror else "Original view", 465, 505, 0.48, MUTED)
    controls = ["D  Details", "Q / Esc  Close"]
    if enrolling:
        _enrollment(canvas, geometry, palm, phase, count, target, show_instruction=show_details)
        if not show_details:
            prompt, prompt_color = _simple_prompt(geometry, palm, scores, phase, hands, feedback)
            _text(canvas, prompt[:100], 20, 529, 0.58, prompt_color, 2)
            _text(canvas, f"{count}/{target} saved  ·  Save sample with SPACE or the button", 20, 655, 0.5, MUTED)
        else:
            controls.insert(0, "Space / Click  Save sample")
    else:
        if show_details:
            _verification(canvas, scores, phase, display_decision)
            controls.insert(0, "S  Screenshot")
            if actual is not None and not image_input:
                controls.insert(0, "T  Record trial")
        else:
            _simple_result(canvas, scores, phase, display_decision)
            prompt, prompt_color = _simple_prompt(
                geometry, palm, scores, phase, hands, feedback, display_decision)
            _text(canvas, prompt, 270, 558, 0.58, prompt_color, 2)
            if actual is not None and not image_input:
                controls.insert(0, "T  Record trial")
    if show_details and not image_input:
        controls.insert(0, "M  Mirror")
        controls.insert(1, "F  Focus/full")
    if show_details:
        _feedback(canvas, feedback)
    cv2.line(canvas, (20, 695), (979, 695), PANEL, 1)
    _text(canvas, "    |    ".join(controls), 20, 717, 0.48, MUTED)
    return canvas
