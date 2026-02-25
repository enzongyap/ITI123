import cv2
import numpy as np
import requests

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    _, img_encoded = cv2.imencode(".jpg", frame)

    response = requests.post(
        "http://localhost:8000/infer",
        files={"file": img_encoded.tobytes()}
    )

    if response.status_code == 200:
        nparr = np.frombuffer(response.content, np.uint8)
        processed = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        cv2.imshow("Processed", processed)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()