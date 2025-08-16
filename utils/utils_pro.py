import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

mp_pose = mp.solutions.pose

COLORS = {
    "marks": (0, 255, 255),
    "lines": (0, 200, 255),
    "text": (0, 255, 0),
    "axis": (200, 200, 200),
    "hud_bg": (30, 30, 30)
}

# Angle history storage
angle_history = {"R-Leg": [], "L-Leg": [], "R-Arm": [], "L-Arm": [], "R-Lean": [], "L-Lean": []}

def process_frame(frame, frame_size):
    frame_w, frame_h = frame_size
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        results = pose.process(frame_rgb)
        landmarks = results.pose_landmarks
        enum_pose = mp_pose.PoseLandmark
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        _draw_axes(frame_bgr, origin=(100, frame_h - 100))

        if landmarks:
            # Points extraction (both sides)
            points = _extract_points(landmarks, frame_w, frame_h, enum_pose)
            angles = _calculate_angles(points)

            # Store angles for history
            for key in angle_history.keys():
                angle_history[key].append(angles[key])

            # Draw skeleton + angles
            _draw_pose(frame_bgr, points, angles)

            # Draw HUD graph in top-right corner
            _draw_hud(frame_bgr, angles)

        return frame_bgr


def _extract_points(landmarks, frame_w, frame_h, enum):
    def gp(lm): return _get_point(landmarks, lm, frame_w, frame_h)
    return {
        "R": {"shoulder": gp(enum.RIGHT_SHOULDER), "elbow": gp(enum.RIGHT_ELBOW), "wrist": gp(enum.RIGHT_WRIST),
              "hip": gp(enum.RIGHT_HIP), "knee": gp(enum.RIGHT_KNEE), "ankle": gp(enum.RIGHT_ANKLE)},
        "L": {"shoulder": gp(enum.LEFT_SHOULDER), "elbow": gp(enum.LEFT_ELBOW), "wrist": gp(enum.LEFT_WRIST),
              "hip": gp(enum.LEFT_HIP), "knee": gp(enum.LEFT_KNEE), "ankle": gp(enum.LEFT_ANKLE)}
    }


def _calculate_angles(p):
    return {
        "R-Leg": _calculate_angle(p["R"]["hip"], p["R"]["knee"], p["R"]["ankle"]),
        "L-Leg": _calculate_angle(p["L"]["hip"], p["L"]["knee"], p["L"]["ankle"]),
        "R-Arm": _calculate_angle(p["R"]["shoulder"], p["R"]["elbow"], p["R"]["wrist"]),
        "L-Arm": _calculate_angle(p["L"]["shoulder"], p["L"]["elbow"], p["L"]["wrist"]),
        "R-Lean": _calculate_angle_vertical(p["R"]["shoulder"], p["R"]["hip"]),
        "L-Lean": _calculate_angle_vertical(p["L"]["shoulder"], p["L"]["hip"]),
    }


def _draw_pose(frame, p, a):
    # Draw lines and points
    for side in ["R", "L"]:
        pts = p[side]
        # Legs
        cv2.line(frame, pts["hip"], pts["knee"], COLORS["lines"], 2)
        cv2.line(frame, pts["knee"], pts["ankle"], COLORS["lines"], 2)
        # Torso
        cv2.line(frame, pts["shoulder"], pts["hip"], COLORS["lines"], 2)
        # Arms
        cv2.line(frame, pts["shoulder"], pts["elbow"], COLORS["lines"], 2)
        cv2.line(frame, pts["elbow"], pts["wrist"], COLORS["lines"], 2)
        # Points
        for point in pts.values():
            cv2.circle(frame, point, 4, COLORS["marks"], -1)

    # Overlay angles as text
    cv2.putText(frame, f'R-Leg: {int(a["R-Leg"])} deg', (p["R"]["knee"][0]+15, p["R"]["knee"][1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
    cv2.putText(frame, f'L-Leg: {int(a["L-Leg"])} deg', (p["L"]["knee"][0]+15, p["L"]["knee"][1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
    cv2.putText(frame, f'R-Arm: {int(a["R-Arm"])} deg', (p["R"]["elbow"][0]+15, p["R"]["elbow"][1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
    cv2.putText(frame, f'L-Arm: {int(a["L-Arm"])} deg', (p["L"]["elbow"][0]+15, p["L"]["elbow"][1]-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)


def _draw_hud(frame, angles):
    """Draws a mini graph of right leg angle history in top-right corner."""
    hud_w, hud_h = 200, 100
    x_start = frame.shape[1] - hud_w - 10
    y_start = 10
    cv2.rectangle(frame, (x_start, y_start), (x_start+hud_w, y_start+hud_h), COLORS["hud_bg"], -1)

    # Plot R-Leg angle history
    history = angle_history["R-Leg"][-50:]  # last 50 frames
    if len(history) > 1:
        norm_hist = [int(y_start+hud_h - (val/180)*hud_h) for val in history]
        for i in range(1, len(norm_hist)):
            x1 = x_start + int((i-1)*hud_w/50)
            y1 = norm_hist[i-1]
            x2 = x_start + int(i*hud_w/50)
            y2 = norm_hist[i]
            cv2.line(frame, (x1, y1), (x2, y2), COLORS["text"], 2)
    cv2.putText(frame, "R-Leg Angle", (x_start+10, y_start+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["text"], 1)


def save_angle_history_plot(output_path):
    """Generates a matplotlib plot for all angles."""
    plt.figure(figsize=(10, 5))
    for key, values in angle_history.items():
        plt.plot(values, label=key)
    plt.xlabel("Frame")
    plt.ylabel("Angle (deg)")
    plt.title("Angle History Over Time")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()


def _get_point(landmarks, landmark, frame_w, frame_h):
    return (int(landmarks.landmark[landmark].x * frame_w), int(landmarks.landmark[landmark].y * frame_h))

def _calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

def _calculate_angle_vertical(a, b):
    a, b = np.array(a), np.array(b)
    ab = a - b
    vertical = np.array([0, -1])
    cos_angle = np.dot(ab, vertical) / (np.linalg.norm(ab) * np.linalg.norm(vertical))
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

def _draw_axes(frame, origin=(100, 100), length=50):
    x_axis_end = (origin[0] + length, origin[1])
    y_axis_end = (origin[0], origin[1] - length)
    cv2.line(frame, origin, x_axis_end, COLORS["axis"], 2)
    cv2.line(frame, origin, y_axis_end, COLORS["axis"], 2)
    cv2.putText(frame, "X", (x_axis_end[0]+10, x_axis_end[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
    cv2.putText(frame, "Y", (y_axis_end[0]-15, y_axis_end[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
