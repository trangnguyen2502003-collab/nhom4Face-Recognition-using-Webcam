import cv2
import numpy as np
import os
import time
from datetime import datetime

# Tạo thư mục lưu ảnh chấm công nếu chưa có
if not os.path.exists('cham_cong'):
    os.makedirs('cham_cong')

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer/trainer.yml')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
font = cv2.FONT_HERSHEY_SIMPLEX

# BẢNG TÊN: Thay tên của bạn vào vị trí số 1 nhé
names = ['Khong ro', 'Chang Ka', 'Nguoi_2'] 

# Biến để ghi nhớ thời gian chấm công gần nhất của mỗi người
last_check_in = {}
# Khoảng thời gian chờ (giây) giữa 2 lần chấm công liên tiếp để khỏi chụp rác máy
COOLDOWN = 10 

cap = cv2.VideoCapture(0)
print("\n[INFO] HE THONG CHAM CONG BAT DAU. Bam phim ESC de thoat.")

while True:
    ret, frame = cap.read()
    if not ret: break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        # Nếu độ sai số dưới 65 (nghĩa là độ chính xác cao)
        if confidence < 65:
            try: name = names[id]
            except: name = f"ID_{id}"
            
            current_time = time.time()
            
            # Kiểm tra xem người này đã chấm công gần đây chưa (chống spam)
            if name not in last_check_in or (current_time - last_check_in[name]) > COOLDOWN:
                # Lấy giờ giấc hiện tại để đặt tên file ảnh
                time_string = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"cham_cong/{name}_{time_string}.jpg"
                
                # CHỤP VÀ LƯU ẢNH
                cv2.imwrite(filename, frame)
                
                # Cập nhật lại thời gian vừa chấm công
                last_check_in[name] = current_time
                
                # In thông báo ra Terminal
                print(f"[THÀNH CÔNG] Đã chấm công và chụp ảnh cho: {name} lúc {time_string}")
            
            # Hiển thị chữ lên màn hình
            cv2.putText(frame, f"{name} - Da cham cong!", (x+5, y-5), font, 0.8, (0, 255, 0), 2)
            
        else:
            name = "Khong ro"
            cv2.putText(frame, str(name), (x+5, y-5), font, 1, (0, 0, 255), 2)

    cv2.imshow('May Cham Cong', frame)
    if cv2.waitKey(10) & 0xFF == 27: break

cap.release()
cv2.destroyAllWindows()
