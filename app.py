from flask import Flask, render_template, Response, jsonify
import cv2
import gesture_engine as ge

app = Flask(__name__)


@app.route('/')
def index():
    return render_template('index.html')


def gen_frames():
    while True:
        frame, _ = ge.get_frame()
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start')
def start():
    ge.start_camera()
    return jsonify(status="started")


@app.route('/stop')
def stop():
    ge.stop_camera()
    return jsonify(status="stopped")


@app.route('/volume')
def volume():
    return jsonify(volume=ge.prev_volume)


if __name__ == "__main__":
    app.run(debug=True)
