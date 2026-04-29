import cv2
import numpy as np
import os

if not os.path.exists('trainer'):
    os.makedirs('trainer')

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
    faceSamples = []
    ids = []
    for imagePath in imagePaths:
        filename = os.path.split(imagePath)[-1]
        
        # Bỏ qua các file rác
        if not filename.startswith("User."):
            continue
            
        try:
            img = cv2.imread(imagePath, cv2.IMREAD_GRAYSCALE)
            face_np = np.array(img, 'uint8')
            
            # Tách lấy ID
            id = int(filename.split(".")[1])
            faces = detector.detectMultiScale(face_np)
            for (x, y, w, h) in faces:
                faceSamples.append(face_np[y:y+h, x:x+w])
                ids.append(id)
        except:
            continue
            
    return faceSamples, ids

# ----- PHẦN BỊ MẤT ĐÃ ĐƯỢC THÊM LẠI Ở ĐÂY -----
print("\n[INFO] Dang huan luyen mo hinh. Vui long doi...")
faces, ids = getImagesAndLabels('dataset')
recognizer.train(faces, np.array(ids))
recognizer.write('trainer/trainer.yml')
print(f"\n[INFO] Da huan luyen xong {len(np.unique(ids))} khuon mat.")
