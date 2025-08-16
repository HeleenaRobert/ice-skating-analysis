import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

COLORS = {
    "marks": (0, 255, 255),   # Landmark points
    "lines": (0, 200, 255),   # Pose lines
    "text": (0, 255, 0),      # Angle text
    "axis": (200, 200, 200)   # X/Y axis
}

def process_frame(frame, frame_size):
    frame_w, frame_h = frame_size
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        results = pose.process(frame_rgb)
        landmarks = results.pose_landmarks
        enum_pose = mp_pose.PoseLandmark
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        # Draw X/Y reference axis (bottom-left corner)
        _draw_axes(frame_bgr, origin=(100, frame_h - 100))

        if landmarks:
            # === RIGHT SIDE LANDMARKS ===
            r_shoulder = _get_point(landmarks, enum_pose.RIGHT_SHOULDER, frame_w, frame_h)
            r_hip = _get_point(landmarks, enum_pose.RIGHT_HIP, frame_w, frame_h)
            r_knee = _get_point(landmarks, enum_pose.RIGHT_KNEE, frame_w, frame_h)
            r_ankle = _get_point(landmarks, enum_pose.RIGHT_ANKLE, frame_w, frame_h)

            # === LEFT SIDE LANDMARKS ===
            l_shoulder = _get_point(landmarks, enum_pose.LEFT_SHOULDER, frame_w, frame_h)
            l_hip = _get_point(landmarks, enum_pose.LEFT_HIP, frame_w, frame_h)
            l_knee = _get_point(landmarks, enum_pose.LEFT_KNEE, frame_w, frame_h)
            l_ankle = _get_point(landmarks, enum_pose.LEFT_ANKLE, frame_w, frame_h)

            # === Draw Lines & Points for Both Sides ===
            for (hip, knee, ankle, shoulder) in [(r_hip, r_knee, r_ankle, r_shoulder),
                                                 (l_hip, l_knee, l_ankle, l_shoulder)]:
                # Lines: hip-knee-ankle + shoulder-hip
                cv2.line(frame_bgr, hip, knee, COLORS["lines"], 2)
                cv2.line(frame_bgr, knee, ankle, COLORS["lines"], 2)
                cv2.line(frame_bgr, shoulder, hip, COLORS["lines"], 2)
                # Points
                for point in [hip, knee, ankle, shoulder]:
                    cv2.circle(frame_bgr, point, 4, COLORS["marks"], -1)

            # === Calculate Angles ===
            # Right Leg
            r_leg_angle = _calculate_angle(r_hip, r_knee, r_ankle)
            r_lean_angle = _calculate_angle_vertical(r_shoulder, r_hip)

            # Left Leg
            l_leg_angle = _calculate_angle(l_hip, l_knee, l_ankle)
            l_lean_angle = _calculate_angle_vertical(l_shoulder, l_hip)

            # === Display Angles ===
            cv2.putText(frame_bgr, f"R-Leg: {int(r_leg_angle)} deg", (r_knee[0]+15, r_knee[1]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
            cv2.putText(frame_bgr, f"R-Lean: {int(r_lean_angle)} deg", (r_hip[0]+15, r_hip[1]-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)

            cv2.putText(frame_bgr, f"L-Leg: {int(l_leg_angle)} deg", (l_knee[0]+15, l_knee[1]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
            cv2.putText(frame_bgr, f"L-Lean: {int(l_lean_angle)} deg", (l_hip[0]+15, l_hip[1]-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)

        return frame_bgr


def _get_point(landmarks, landmark, frame_w, frame_h):
    """Convert normalized landmark to pixel coordinates."""
    x = int(landmarks.landmark[landmark].x * frame_w)
    y = int(landmarks.landmark[landmark].y * frame_h)
    return (x, y)

def _calculate_angle(a, b, c):
    """Calculate angle ABC (in degrees)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return angle

def _calculate_angle_vertical(a, b):
    """Angle between AB and vertical axis."""
    a, b = np.array(a), np.array(b)
    ab = a - b
    vertical = np.array([0, -1])
    cos_angle = np.dot(ab, vertical) / (np.linalg.norm(ab) * np.linalg.norm(vertical))
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return angle

def _draw_axes(frame, origin=(100, 100), length=50):
    """Draw X/Y axes."""
    x_axis_end = (origin[0] + length, origin[1])
    y_axis_end = (origin[0], origin[1] - length)
    cv2.line(frame, origin, x_axis_end, COLORS["axis"], 2)
    cv2.line(frame, origin, y_axis_end, COLORS["axis"], 2)
    cv2.putText(frame, "X", (x_axis_end[0]+10, x_axis_end[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
    cv2.putText(frame, "Y", (y_axis_end[0]-15, y_axis_end[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
