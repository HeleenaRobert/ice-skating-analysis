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

        # Draw X/Y reference axis
        _draw_axes(frame_bgr, origin=(100, frame_h - 100))

        if landmarks:
            # === RIGHT SIDE LANDMARKS ===
            r_shoulder = _get_point(landmarks, enum_pose.RIGHT_SHOULDER, frame_w, frame_h)
            r_elbow = _get_point(landmarks, enum_pose.RIGHT_ELBOW, frame_w, frame_h)
            r_wrist = _get_point(landmarks, enum_pose.RIGHT_WRIST, frame_w, frame_h)
            r_hip = _get_point(landmarks, enum_pose.RIGHT_HIP, frame_w, frame_h)
            r_knee = _get_point(landmarks, enum_pose.RIGHT_KNEE, frame_w, frame_h)
            r_ankle = _get_point(landmarks, enum_pose.RIGHT_ANKLE, frame_w, frame_h)

            # === LEFT SIDE LANDMARKS ===
            l_shoulder = _get_point(landmarks, enum_pose.LEFT_SHOULDER, frame_w, frame_h)
            l_elbow = _get_point(landmarks, enum_pose.LEFT_ELBOW, frame_w, frame_h)
            l_wrist = _get_point(landmarks, enum_pose.LEFT_WRIST, frame_w, frame_h)
            l_hip = _get_point(landmarks, enum_pose.LEFT_HIP, frame_w, frame_h)
            l_knee = _get_point(landmarks, enum_pose.LEFT_KNEE, frame_w, frame_h)
            l_ankle = _get_point(landmarks, enum_pose.LEFT_ANKLE, frame_w, frame_h)

            # === DRAW LINES (Legs + Arms + Torso) ===
            for (shoulder, elbow, wrist, hip, knee, ankle) in [
                (r_shoulder, r_elbow, r_wrist, r_hip, r_knee, r_ankle),
                (l_shoulder, l_elbow, l_wrist, l_hip, l_knee, l_ankle)]:
                
                # Legs
                cv2.line(frame_bgr, hip, knee, COLORS["lines"], 2)
                cv2.line(frame_bgr, knee, ankle, COLORS["lines"], 2)
                # Torso
                cv2.line(frame_bgr, shoulder, hip, COLORS["lines"], 2)
                # Arms
                cv2.line(frame_bgr, shoulder, elbow, COLORS["lines"], 2)
                cv2.line(frame_bgr, elbow, wrist, COLORS["lines"], 2)
                
                # Points
                for point in [shoulder, elbow, wrist, hip, knee, ankle]:
                    cv2.circle(frame_bgr, point, 4, COLORS["marks"], -1)

            # === ANGLE CALCULATIONS ===
            # Legs
            r_leg_angle = _calculate_angle(r_hip, r_knee, r_ankle)
            l_leg_angle = _calculate_angle(l_hip, l_knee, l_ankle)

            # Leans
            r_lean_angle = _calculate_angle_vertical(r_shoulder, r_hip)
            l_lean_angle = _calculate_angle_vertical(l_shoulder, l_hip)

            # Arms
            r_arm_angle = _calculate_angle(r_shoulder, r_elbow, r_wrist)
            l_arm_angle = _calculate_angle(l_shoulder, l_elbow, l_wrist)

            # === DISPLAY ANGLES ===
            # Legs
            cv2.putText(frame_bgr, f"R-Leg: {int(r_leg_angle)} deg", (r_knee[0]+15, r_knee[1]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
            cv2.putText(frame_bgr, f"L-Leg: {int(l_leg_angle)} deg", (l_knee[0]+15, l_knee[1]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)

            # Leans
            cv2.putText(frame_bgr, f"R-Lean: {int(r_lean_angle)} deg", (r_hip[0]+15, r_hip[1]-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
            cv2.putText(frame_bgr, f"L-Lean: {int(l_lean_angle)} deg", (l_hip[0]+15, l_hip[1]-35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)

            # Arms
            cv2.putText(frame_bgr, f"R-Arm: {int(r_arm_angle)} deg", (r_elbow[0]+15, r_elbow[1]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)
            cv2.putText(frame_bgr, f"L-Arm: {int(l_arm_angle)} deg", (l_elbow[0]+15, l_elbow[1]-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text"], 2)

        return frame_bgr


def _get_point(landmarks, landmark, frame_w, frame_h):
    x = int(landmarks.landmark[landmark].x * frame_w)
    y = int(landmarks.landmark[landmark].y * frame_h)
    return (x, y)

def _calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return angle

def _calculate_angle_vertical(a, b):
    a, b = np.array(a), np.array(b)
    ab = a - b
    vertical = np.array([0, -1])
    cos_angle = np.dot(ab, vertical) / (np.linalg.norm(ab) * np.linalg.norm(vertical))
    angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    return angle

def _draw_axes(frame, origin=(100, 100), length=50):
    x_axis_end = (origin[0] + length, origin[1])
    y_axis_end = (origin[0], origin[1] - length)
    cv2.line(frame, origin, x_axis_end, COLORS["axis"], 2)
    cv2.line(frame, origin, y_axis_end, COLORS["axis"], 2)
    cv2.putText(frame, "X", (x_axis_end[0]+10, x_axis_end[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
    cv2.putText(frame, "Y", (y_axis_end[0]-15, y_axis_end[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["axis"], 2)
