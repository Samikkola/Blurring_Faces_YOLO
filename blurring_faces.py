import os
import cv2
from ultralytics import YOLO

# Load video
cap = cv2.VideoCapture("data/data/people_walking.mp4")
assert cap.isOpened(), "Error reading video file"

# Video writer setup
w, h, fps = (int(cap.get(x)) for x in (
    cv2.CAP_PROP_FRAME_WIDTH,
    cv2.CAP_PROP_FRAME_HEIGHT,
    cv2.CAP_PROP_FPS))

#saves the results in deticated folder (creates the folder if needed)
output_folder = "results"
os.makedirs(output_folder, exist_ok=True)
output_path = os.path.join(output_folder, "blurring_results.avi")

video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# load YOLO model
model = YOLO("yolo11n.pt")

#function to blur only top portion of the person
def blur_top_region(image, box, blur_ratio=0.4):
    x1, y1, x2, y2 = map(int, box)
    width = x2 - x1
    height = y2 - y1

    # top 20% of the box
    top_height = int(height * 0.2)
    top_y2 = y1 + top_height

    # extract region
    top_region = image[y1:top_y2, x1:x2]

    # compute kernel size based on blur_ratio
    ksize = int(max(3, blur_ratio * width))
    if ksize % 2 == 0:
        ksize += 1

    # apply blur
    blurred = cv2.GaussianBlur(top_region, (ksize, ksize), 0)
    image[y1:top_y2, x1:x2] = blurred
    return image

# process video
while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Video frame is empty, or processing is complete.")
        break

    results = model(frame, conf=0.1) #keeping threshold low to reduce mistakes
    
    for r in results:
        for i, box in enumerate(r.boxes.xyxy):  # xyxy format
            
            #only detects humans (class 0)
            cls = int(r.boxes.cls[i].tolist())
            if cls != 0:
                continue

            #convert box
            x1,y1,x2,y2 = map(int, box.tolist())
            #confidence score
            conf = float(r.boxes.conf[i])
            #bounding box around people
            cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
            #writes the confindence score
            cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2)
            #apply blur
            frame = blur_top_region(frame, box.tolist())
    
    video_writer.write(frame)

    cv2.imshow("Processing...", frame) #Shows the frames, ctr+C on the command line to exit early

    if cv2.waitKey(1) & 0xFF == ord('q'): # slows the process and enables pressing q to exit early
        break

#end the process when done
cap.release()
video_writer.release()
cv2.destroyAllWindows()