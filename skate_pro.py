import cv2
import os
from utils.video_utils import create_video_capture, create_video_writer
from utils.utils_pro import process_frame, save_angle_history_plot


# Input and output paths
input_video = "input/sample_skating_video.mp4"
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# Setup video capture and writer
cap, fps, frame_size = create_video_capture(input_video)
output_path = os.path.join(output_dir, os.path.splitext(os.path.basename(input_video))[0] + "_pro.mp4")
writer = create_video_writer(output_path, fps, frame_size)

print("Processing frames, please wait...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Process frame and annotate with skating angles
    annotated_frame = process_frame(frame, frame_size)
    writer.write(annotated_frame)

print(f"Processing completed. Output saved at: {output_path}")


cap.release()
writer.release()
cv2.destroyAllWindows()

# After video loop:
save_angle_history_plot("output/angle_history.png")
print("Angle history plot saved as output/angle_history_pro.png")
