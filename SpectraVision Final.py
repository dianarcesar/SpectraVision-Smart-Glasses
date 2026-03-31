#Team Name: SpectraVision
#Team Number: 9
#Team Members: Jaedyn Kirvin, Kavya Anamandala, Diana Cesar
#Class: COSC 1352, Section 03
'''Description: SpectraVision are smart glasses designed for the visually-impaired. Using object and text recognition models,
the user can take a photo by pressing a button and it will process the image. The speaker attached to the glasses will output
the detected object and/or text. The other button attached will switch between the text recognition mode and object detection
mode. The user interface depicts the live camera feed on the right, and the image processed is shown on the left. The label
below the video and image will show the detection mode selected.'''
#################################################################################################################################

#Import necessary libraries
import tkinter as tk  #GUI interface
import RPi.GPIO as GPIO  #Button interaction
import cv2  #Camera processing
import numpy as np  #Numerical computations
import pyttsx3  #Text to speak
from tflite_runtime.interpreter import Interpreter  #Runs models more smoothly on Pi
from tkinter import PhotoImage  #Allows image upload (for logo)
from PIL import Image, ImageTk  #Allows image upload (for logo)
import pytesseract  #Text detection
import threading  #Run GUI and camera feed at the same time
import time  #Time threshold for button interaction
import sys  #System exit

#Initialize the main window
root = tk.Tk()
root.title("SpectraVision GUI")
root.geometry("1100x750")
root.configure(bg="white")

#Load the SpectraVision logo
logo_path = "SpectraVisionLogo.png"
logo_image = PhotoImage(file=logo_path)

#Create a label for the logo
logo_label = tk.Label(root, image=logo_image, bg="white")
logo_label.place(relx=0.5, rely=0.15, anchor="center")

#Create a label to show the recognition mode
mode_label = tk.Label(root, text="Recognition Mode: Object Recognition", font=("Arial", 16), bg="#1976D2", fg="white", relief="solid", bd=2, padx=20, pady=10)
mode_label.place(relx=0.5, rely=0.85, anchor="center")

#Create a frame for the camera preview
camera_border_frame = tk.Frame(root, width=500, height=380, bg="#1976D2") 
camera_border_frame.place(relx=0.75, rely=0.5, anchor="center")

#Create a frame for the actual camera feed
camera_frame = tk.Frame(camera_border_frame, width=480, height=360, bg="black") 
camera_frame.place(relx=0.5, rely=0.5, anchor="center") 

#Create a label inside the frame to hold the camera feed
camera_label = tk.Label(camera_frame)
camera_label.place(relx=0.5, rely=0.5, anchor="center") 

#Create a frame for the processed image
image_border_frame = tk.Frame(root, width=500, height=380, bg="#1976D2") 
image_border_frame.place(relx=0.25, rely=0.5, anchor="center")

#Create a frame for the processed image
processed_image_frame = tk.Frame(image_border_frame, width=480, height=360, bg="gray")
processed_image_frame.place(relx=0.5, rely=0.5, anchor="center")

#Create a label inside the frame that will show the processed image
processed_image_label = tk.Label(processed_image_frame, text="Image Processed Here", bg="white", font=("Arial", 14))
processed_image_label.place(relx=0.5, rely=0.5, anchor="center")

#Set up GPIO for Button 1 (change detection mode) and Button 2 (capture photo)
BUTTON_PIN_1 = 17  #GPIO pin for changing mode
BUTTON_PIN_2 = 27  #GPIO pin for capturing photo
GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN_1, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(BUTTON_PIN_2, GPIO.IN, pull_up_down=GPIO.PUD_UP)

#Initialize camera feed
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

#Initialize pyttsx3 engine for text-to-speech
engine = pyttsx3.init()
engine.setProperty('rate', 100)
engine.setProperty('volume', 1)

#Load EfficientNet_Lite0 model for object recognition
with open("labels.txt", "r") as f:
    LABELS = [line.strip() for line in f.readlines()]

interpreter = Interpreter(model_path="efficientnet_lite0.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]
floating_model = input_details[0]['dtype'] == np.float32

#Global variables for tracking mode and captured image
is_detection_mode = True  #Boolean to track if user is in object recognition mode
detected_image_window = None
button_pressed = False  #Flag to ensure the button press is only processed once
mode_switching = False  #Flag to prevent mode switching bounce

#Time interval to prevent button presses from being too fast (5 seconds minimum)
MIN_TIME_INTERVAL = 5  #5 seconds minimum interval
last_button_press_time = time.time()  #Keep track of the last button press time

#Function to change detection mode and announce the mode change
def change_mode(channel):
    global is_detection_mode, mode_switching, last_button_press_time

    current_time = time.time()
    if current_time - last_button_press_time < MIN_TIME_INTERVAL:
        return
    
    last_button_press_time = current_time
    if mode_switching:
        return
    mode_switching = True

    if is_detection_mode:
        is_detection_mode = False
        mode_label.config(bg="#4CAF50", text="Recognition Mode: Text Recognition")
        camera_border_frame.config(bg="#4CAF50")
        image_border_frame.config(bg="#4CAF50")
        engine.say("Text recognition mode activated")
    else:
        is_detection_mode = True
        mode_label.config(bg="#1976D2", text="Recognition Mode: Object Recognition")
        camera_border_frame.config(bg="#1976D2")
        image_border_frame.config(bg="#1976D2")
        engine.say("Object recognition mode activated")
    
    engine.runAndWait()
    mode_switching = False

# Function to capture photo and process it based on the current mode
def capture_photo(channel):
    global button_pressed, last_button_press_time

    current_time = time.time()
    if current_time - last_button_press_time < MIN_TIME_INTERVAL:
        return
    
    last_button_press_time = current_time

    if button_pressed:
        return
    
    button_pressed = True

    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        button_pressed = False
        return

    print("Photo taken.")
    engine.say("Photo taken")
    engine.runAndWait()

    if is_detection_mode:
        img = cv2.resize(frame, (width, height))
        input_data = np.expand_dims(img, axis=0)
        if floating_model:
            input_data = (np.float32(input_data) - 127.5) / 127.5

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        output_data = interpreter.get_tensor(output_details[0]['index'])[0]
        top_class = np.argmax(output_data)
        score = output_data[top_class]

        label = LABELS[top_class + 1] if top_class + 1 < len(LABELS) else f"Class {top_class}"
        result_text = f"{label} ({score:.2f})"

        engine.say(f"Detected: {label}")
        engine.runAndWait()
        print(f"Detected: {label} with score: {score:.2f}")

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(img_pil)
        processed_image_label.config(image=img_tk, text="")
        processed_image_label.image = img_tk

    else:
        print("Analyzing text...")
        engine.say("Analyzing text")
        engine.runAndWait()
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)

        h, w, _ = frame.shape
        boxes = pytesseract.image_to_boxes(binary)

        for b in boxes.splitlines():
            b = b.split()
            x, y, x2, y2 = int(b[1]), int(b[2]), int(b[3]), int(b[4])
            cv2.rectangle(frame, (x, h - y), (x2, h - y2), (0, 255, 0), 2)

        text = pytesseract.image_to_string(frame)
        engine.say(f"Detected text: {text}")
        engine.runAndWait()
        print(f"Detected text: {text}.")

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(img_pil)
        processed_image_label.config(image=img_tk, text="")
        processed_image_label.image = img_tk

    time.sleep(0.5)
    button_pressed = False

GPIO.add_event_detect(BUTTON_PIN_1, GPIO.FALLING, callback=change_mode, bouncetime=300)
GPIO.add_event_detect(BUTTON_PIN_2, GPIO.FALLING, callback=capture_photo, bouncetime=300)

def camera_feed():
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img_tk = ImageTk.PhotoImage(img)
        camera_label.config(image=img_tk)
        camera_label.image = img_tk

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            sys.exit()

    cap.release()
    GPIO.cleanup()
    cv2.destroyAllWindows()

camera_thread = threading.Thread(target=camera_feed, daemon=True)
camera_thread.start()

engine.say("Object recognition mode activated")
engine.runAndWait()

root.mainloop()