import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

# Colors for drawing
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
            # Extract relevant points
            hip = _get_point(landmarks, enum_pose.RIGHT_HIP, frame_w, frame_h)
            knee = _get_point(landmarks, enum_pose.RIGHT_KNEE, frame_w, frame_h)
            ankle = _get_point(landmarks, enum_pose.RIGHT_ANKLE, frame_w, frame_h)
            shoulder = _get_point(landmarks, enum_pose.RIGHT_SHOULDER, frame_w, frame_h)

            # Draw pose lines (hip-knee-ankle, shoulder-hip)
            cv2.line(frame_bgr, hip, knee, COLORS["lines"], 2)
            cv2.line(frame_bgr, knee, ankle, COLORS["lines"], 2)
            cv2.line(frame_bgr, shoulder, hip, COLORS["lines"], 2)

            # Draw landmarks
            for point in [hip, knee, ankle, shoulder]:
                cv2.circle(frame_bgr, point, 4, COLORS["marks"], -1)

            # Calculate and overlay angles
            leg_angle = _calculate_angle(hip, knee, ankle)
            lean_angle = _calculate_angle_vertical(shoulder, hip)

            cv2.putText(frame_bgr, f"Leg: {int(leg_angle)} deg", 
                        (knee[0] + 20, knee[1] - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["text"], 2)

            cv2.putText(frame_bgr, f"Lean: {int(lean_angle)} deg", 
                        (hip[0] + 20, hip[1] - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["text"], 2)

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
    """Calculate angle between segment AB and vertical (Y-axis)."""
    a, b = np.array(a), np.array(b)
    ab = a - b
    vertical = np.array([0, -1])  # Unit vertical vector
    cos_angle = np.dot(ab, vertical) / (np.linalg.norm(ab) * np.linalg.norm(vertical))
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return angle

def _draw_axes(frame, origin=(100, 100), length=50):
    """Draw X (horizontal) and Y (vertical) axis lines."""
    x_axis_end = (origin[0] + length, origin[1])
    y_axis_end = (origin[0], origin[1] - length)
    cv2.line(frame, origin, x_axis_end, COLORS["axis"], 2)
    cv2.line(frame, origin, y_axis_end, COLORS["axis"], 2)
    cv2.putText(frame, "X", (x_axis_end[0] + 10, x_axis_end[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
    cv2.putText(frame, "Y", (y_axis_end[0] - 15, y_axis_end[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
