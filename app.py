from flask import Flask, render_template, request,send_from_directory,Response
from ultralytics import YOLO
import cv2
import os

app = Flask(__name__)
model = YOLO("yolov8n.pt")


@app.route('/',methods = ["GET"])
def index():
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened:
        print("Camera not opened ")
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            else:
                results = model(frame)

                for result in results:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    for box in boxes:
                        
                        x1,y1,x2,y2 = map(int,box[:4])
                        
                        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                ret, buffer = cv2.imencode('.jpg', frame)
                frame = buffer.tobytes()

                yield (b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    finally:
        cap.release()
            



if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)