#!/usr/bin/env python3

import cv2
import threading
import time
import paho.mqtt.client as mqtt
import numpy as np
from flask import Flask, Response
from PIL import Image, ImageDraw, ImageFont
import rospy
from sensor_msgs.msg import CompressedImage, Temperature, BatteryState
import signal
import sys
import os

app = Flask(__name__)

VERSION = "1.5"

current_directory = os.path.dirname(os.path.realpath(__file__)) + "/"
#print(f"cwd: {current_directory}")

# Icon paths
BATTERY_ICON_PATH = current_directory+'icons/battery.png'
TEMP_ICON_PATH = current_directory+'icons/thermometer.png'
RIGHT_ARROW_ICON_PATH = current_directory+'icons/right_arrow.png'

# MQTT Config
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
PITCH_TOPIC = "sensors/imu/pitch_deg"
ROLL_TOPIC = "sensors/imu/roll_deg"

# ROS Topics
ROS_PUBLISHED_VIDEO_TOPIC = '/usb_front_camera/160fov/image_raw/compressed'
ROS_BATTERY_TOPIC = "/battery"
ROS_CPU_TEMPERATURE_TOPIC = "/sensors/thermal/cpu"

# Define video source
VIDEO_DEVICE = "/dev/camera_center_160fov"

hud_data = {
    "pitch": 0.0,
    "roll": 0.0,
    "battery": 0,
    "temperature": 0
}

latest_frame = None
lock = threading.Lock()
stop_event = threading.Event()  # Graceful shutdown flag

def on_connect(client, userdata, flags, rc):
    print(f"Connected to MQTT Broker with result code {rc}")
    client.subscribe([(PITCH_TOPIC, 0), (ROLL_TOPIC, 0)])

def on_message(client, userdata, msg):
    try:
        payload = msg.payload.decode()
        if msg.topic == PITCH_TOPIC:
            hud_data["pitch"] = float(payload)
        elif msg.topic == ROLL_TOPIC:
            hud_data["roll"] = float(payload)
    except Exception as e:
        print(f"Error parsing MQTT message: {e}")

def start_mqtt_client():
    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_BROKER, MQTT_PORT, 60)

    while not stop_event.is_set():
        client.loop(timeout=1.0)

def temperature_callback(msg):
    hud_data["temperature"] = round(msg.temperature)
    #print(f"temperature: {msg.temperature}")

def battery_callback(msg):
    hud_data["battery"] = int(msg.percentage * 100)
    #print(f"batt%: {msg.percentage*100}")

def overlay_icon(frame, icon, x, y, scale=1.0):
    h, w = icon.shape[:2]
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized_icon = cv2.resize(icon, (new_w, new_h))

    if resized_icon.shape[2] == 4:
        icon_bgr = resized_icon[:, :, :3]
        mask = resized_icon[:, :, 3] / 255.0
        roi = frame[y:y+new_h, x:x+new_w]
        for c in range(3):
            roi[:, :, c] = (1 - mask) * roi[:, :, c] + mask * icon_bgr[:, :, c]
        frame[y:y+new_h, x:x+new_w] = roi
    else:
        frame[y:y+new_h, x:x+new_w] = resized_icon

def draw_unicode_text(frame, text, position, font_size=12, color=(0, 0, 0)):
    cv_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(cv_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    draw.text(position, text, font=font, fill=color[::-1])
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def video_capture_loop(ros_image_pub):
    global latest_frame
    cap = cv2.VideoCapture(VIDEO_DEVICE)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video device")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    overlay_height = height // 4

    battery_icon = cv2.imread(BATTERY_ICON_PATH, cv2.IMREAD_UNCHANGED)
    temp_icon = cv2.imread(TEMP_ICON_PATH, cv2.IMREAD_UNCHANGED)
    arrow_icon = cv2.imread(RIGHT_ARROW_ICON_PATH, cv2.IMREAD_UNCHANGED)

    while not rospy.is_shutdown() and not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            continue

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, overlay_height), (255, 255, 255), -1)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Unicode Pitch/Roll text
        pitch_roll_text = f'Pitch: {hud_data["pitch"]:.2f}°  Roll: {hud_data["roll"]:.2f}°'
        font_size = 16
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        text_width, text_height = font.getsize(pitch_roll_text)
        center_x = (width - text_width) // 2
        text_y = int(overlay_height * 0.2)
        frame = draw_unicode_text(frame, pitch_roll_text, (center_x, text_y), font_size=font_size)

        padding = int(overlay_height * 0.1)
        remaining_height = overlay_height - (text_y + text_height + padding * 2)
        max_icon_height = (remaining_height - padding) / 2
        icon_scale = min(
            max_icon_height / battery_icon.shape[0],
            max_icon_height / temp_icon.shape[0],
            1.0
        )
        battery_y = text_y + text_height + padding
        temp_y = battery_y + int(battery_icon.shape[0] * icon_scale) + padding

        max_arrow_height = overlay_height * 0.6
        arrow_scale = min(max_arrow_height / arrow_icon.shape[0], 1.0)
        arrow_w = int(arrow_icon.shape[1] * arrow_scale)
        arrow_h = int(arrow_icon.shape[0] * arrow_scale)
        arrow_x = (frame.shape[1] - arrow_w) // 2
        arrow_y = (overlay_height - arrow_h) // 2
        arrow_y += int(overlay_height * 0.2)

        overlay_icon(frame, arrow_icon, arrow_x, arrow_y, scale=arrow_scale)
        overlay_icon(frame, battery_icon, padding, battery_y, scale=icon_scale)
        overlay_icon(frame, temp_icon, padding, temp_y, scale=icon_scale)

        battery_temp_font_size = 12
        vertical_adjustment = -10
        text_x = int(padding + battery_icon.shape[1] * icon_scale + padding)
        text_y_battery = int(battery_y + (battery_icon.shape[0] * icon_scale * 0.7))
        text_y_temp = int(temp_y + (temp_icon.shape[0] * icon_scale * 0.7))

        frame = draw_unicode_text(frame, f'{hud_data["battery"]}%', 
                                  (text_x, text_y_battery + vertical_adjustment), 
                                  font_size=battery_temp_font_size)
        frame = draw_unicode_text(frame, f'{hud_data["temperature"]}°C', 
                                  (text_x, text_y_temp + vertical_adjustment), 
                                  font_size=battery_temp_font_size)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue

        msg = CompressedImage()
        msg.header.stamp = rospy.Time.now()
        msg.format = "jpeg"
        msg.data = np.array(buffer).tobytes()
        ros_image_pub.publish(msg)

        with lock:
            latest_frame = buffer.tobytes()

    cap.release()

@app.route('/video_feed')
def video_feed():
    def mjpeg_stream():
        while not stop_event.is_set():
            with lock:
                if latest_frame is not None:
                    frame = latest_frame
                else:
                    continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.05)
    return Response(mjpeg_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def signal_handler(sig, frame):
    print("Shutdown requested... exiting gracefully.")
    stop_event.set()
    sys.exit(0)

if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    mqtt_thread = threading.Thread(target=start_mqtt_client, daemon=True)
    mqtt_thread.start()

    rospy.init_node('hud_video_publisher', anonymous=True)
    ros_image_pub = rospy.Publisher(ROS_PUBLISHED_VIDEO_TOPIC, CompressedImage, queue_size=1)

    rospy.Subscriber(ROS_CPU_TEMPERATURE_TOPIC, Temperature, temperature_callback)
    rospy.Subscriber(ROS_BATTERY_TOPIC, BatteryState, battery_callback)

    video_thread = threading.Thread(target=video_capture_loop, args=(ros_image_pub,), daemon=True)
    video_thread.start()

    app.run(host='0.0.0.0', port=8090, threaded=True)
