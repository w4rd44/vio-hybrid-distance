import cv2

URL = "http://192.168.18.63:8080/video"
cap = cv2.VideoCapture(URL)
while True:
    ok, frame = cap.read()
    if not ok:
        print("Stream nahi mili")
        break
    cv2.imshow("Phone camera", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
