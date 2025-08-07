# Importing all required libraries
import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite

#Model Path and Class Names

MODEL_PATH = "/home/admin/leaf-project/models/model_unquant.tflite"

# The leaf class labels in the same order as your TFLite model output and as well as dataset
CLASS_NAMES = [
    "Prunus cerasifera'Nigra'-Purple leaf Plum", "Caprifoliaceae–Pheasant Berry", "Cupressaceae–Thuja plicata",
    "Garryaceae–Japanese Laurel", "Fabaceae–Bicolor Lespedeza", "Apocynaceae–Star Jasmine",
    "Taxus baccata–English yew", "Genus Rosa–Wild Rose", "Quercus Rubra–Red Oak",
    "Acerifolio–Platanus", "Hedera Helix–English Ivy", "Chelidonium majus–greater celandine",
    "Corylus avellana–Hazel", "Castanea sativa–Sweet chestnut", "Populus alba–white poplar",
    "Acer negundo–Box elder", "Papaver sp–Poppy", "Polypodium vulgare–Common polypody",
    "Pinus sp–pine", "Fraxinus sp–Ash"
]

# TFLite Model Setup 

# for Loading the TensorFlow Lite model
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# GUI appearance settings
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

#  Image preprocessing functions 

def preprocess_cv(img):
    """
    Preprocess an OpenCV image for TFLite inference:
    - Resize to 224x224
    - Convert BGR to RGB
    - Normalize to [0,1]
    - Add batch dimension
    """
    img = cv2.resize(img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def preprocess_pil(img):
    """
    Preprocess a PIL image (from uploaded file) for TFLite inference.
    """
    img = img.resize((224, 224))
    img = np.array(img)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# function for prediction

def predict(img):
    """
    runs inference on the input image (already preprocessed) and return
    the predicted class name and confidence.
    """
    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    class_idx = np.argmax(output)
    confidence = float(output[0][class_idx])
    return CLASS_NAMES[class_idx], confidence

# main class for application

class App(ctk.CTk):
    """
    Main application class. Manages switching between all pages.
    """
    def __init__(self):
        super().__init__()
        self.title("Leaf-Based Tree Recognition")
        self.geometry("860x670")
        self.resizable(False, False)
        # for creating and storing pages 
        self.frames = {}
        for F in (WelcomePage, CapturePage, ResultPage):
            frame = F(parent=self, controller=self)
            self.frames[F] = frame
            frame.place(relx=0, rely=0, relwidth=1, relheight=1)
        # welcome page
        self.show_frame(WelcomePage)

    def show_frame(self, page, **kwargs):
        """
        Brings the selected page/frame to the front.
        """
        frame = self.frames[page]
        if kwargs:
            frame.set_data(**kwargs)
        frame.tkraise()

# welcome page

class WelcomePage(ctk.CTkFrame):
    """
    The first page users see is a Brief introduction and "Start" button.
    """
    def __init__(self, parent, controller):
        super().__init__(parent)
        ctk.CTkLabel(
            self, text="🌿 Welcome to Leaf-Based Tree Recognition 🌿",
            font=("Arial", 28, "bold")
        ).pack(pady=40)
        ctk.CTkLabel(
            self,
            text="This system identifies tree species by analysing leaf images.\n"
                 "You can capture a photo from your camera, or upload an existing leaf image.",
            font=("Arial", 17), wraplength=720
        ).pack(pady=30)
        ctk.CTkButton(
            self, text="Start Recognition", font=("Arial", 18, "bold"),
            command=lambda: controller.show_frame(CapturePage)
        ).pack(pady=45)

# capturing and uploding image option

class CapturePage(ctk.CTkFrame):
    """
    Main recognition page. Handles live camera preview, image capture, and upload.
    """
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.controller = controller
        ctk.CTkLabel(self, text="Leaf Recognition", font=("Arial", 22, "bold")).pack(pady=14)

        # label for camera image
        self.camera_label = ctk.CTkLabel(self)
        self.camera_label.pack(pady=6)

        # buttons for upload and capture 
        btn_row = ctk.CTkFrame(self)
        btn_row.pack(pady=8)
        self.capture_btn = ctk.CTkButton(
            btn_row, text="Capture & Recognise", font=("Arial", 16, "bold"),
            fg_color="#0080ff", hover_color="#0055cc", command=self.capture_and_predict
        )
        self.capture_btn.grid(row=0, column=0, padx=10)
        self.upload_btn = ctk.CTkButton(
            btn_row, text="Upload Leaf Image", font=("Arial", 16, "bold"),
            fg_color="#22cc88", hover_color="#149966", command=self.upload_image
        )
        self.upload_btn.grid(row=0, column=1, padx=10)

        # area for showing upload imge preview 
        self.upload_preview = ctk.CTkLabel(self, text="")
        self.upload_preview.pack(pady=10)
        self.recognise_uploaded_btn = None  # Recognise button for uploaded image

        ctk.CTkButton(self, text="Back to Home", font=("Arial", 15),
                      command=lambda: controller.show_frame(WelcomePage)).pack(pady=7)
        # openCV camera setup
        self.cap = cv2.VideoCapture(0)
        self.current_frame = None
        self.after(10, self.update_camera)
        self.uploaded_img = None

    def update_camera(self):
        """
        Continuously grab frames from webcam and update camera preview label.
        """
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            img = img.resize((760, 440))
            imgtk = ImageTk.PhotoImage(img)
            self.camera_label.configure(image=imgtk)
            self.camera_label.image = imgtk
        self.after(30, self.update_camera)

    def capture_and_predict(self):
        """
        Called when 'Capture & Recognise' is pressed.
        Grabs the latest webcam frame and predicts.
        """
        if self.current_frame is not None:
            img = preprocess_cv(self.current_frame)
            label, conf = predict(img)
            self.controller.show_frame(ResultPage, label=label, conf=conf)

    def upload_image(self):
        """
        Opens file dialog for uploading an image.
        Shows preview and 'Recognise Uploaded Image' button.
        """
        file_path = ctk.filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg")])
        if file_path:
            img = Image.open(file_path).convert("RGB")
            # showing small prev
            img_small = img.copy()
            img_small.thumbnail((320, 220))
            imgtk = ImageTk.PhotoImage(img_small)
            self.upload_preview.configure(image=imgtk, text="")
            self.upload_preview.image = imgtk
            self.uploaded_img = img
            # Add/replace recognise  button
            if self.recognise_uploaded_btn is not None:
                self.recognise_uploaded_btn.destroy()
            self.recognise_uploaded_btn = ctk.CTkButton(
                self, text="Recognise Uploaded Image", font=("Arial", 16, "bold"),
                fg_color="#0080ff", hover_color="#0055cc", command=self.recognise_uploaded
            )
            self.recognise_uploaded_btn.pack(pady=8)

    def recognise_uploaded(self):
        """
        Predicts the uploaded image and go to result page.
        """
        if self.uploaded_img is not None:
            img = preprocess_pil(self.uploaded_img)
            label, conf = predict(img)
            self.controller.show_frame(ResultPage, label=label, conf=conf)

    def set_data(self, **kwargs):
        """
        Resets preview area when returning to this page.
        """
        self.upload_preview.configure(image=None, text="")
        self.uploaded_img = None
        if self.recognise_uploaded_btn is not None:
            self.recognise_uploaded_btn.destroy()
            self.recognise_uploaded_btn = None

    def destroy(self):
        """
        this make sure the webcam is released if the window is closed.
        """
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        super().destroy()

# result page 

class ResultPage(ctk.CTkFrame):
    """
    this page to display the recognition result.
    """
    def __init__(self, parent, controller):
        super().__init__(parent)
        self.label = ctk.CTkLabel(self, text="", font=("Arial", 22, "bold"))
        self.label.pack(pady=45)
        self.confidence_label = ctk.CTkLabel(self, text="", font=("Arial", 18))
        self.confidence_label.pack(pady=16)
        ctk.CTkButton(self, text="Recognise Another Leaf", font=("Arial", 16),
                      command=lambda: controller.show_frame(CapturePage)).pack(pady=18)
        ctk.CTkButton(self, text="Home", font=("Arial", 15),
                      command=lambda: controller.show_frame(WelcomePage)).pack(pady=4)

    def set_data(self, label="", conf=0.0):
        """
        Sets the result information when this page is shown.
        """
        self.label.configure(text=f"Tree: {label}")
        self.confidence_label.configure(text=f"Confidence: {conf:.2f}")

# main loop 
if __name__ == "__main__":
    app = App()
    app.mainloop()
