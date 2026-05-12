import cv2
import numpy as np
import tensorflow
from tensorflow.keras.models import load_model

def model():
    model = load_model('emotion_detector.keras')
    emotion_labels=['Angry','Fear','Happy','Sad','Surprise']
    return model,emotion_labels

def video_capture(model,emotion_labels):

    cap=cv2.VideoCapture(0)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('output.avi', fourcc, 10, (640, 480))
    harr_cascade = cv2.CascadeClassifier('haar_face.xml')

    while  True:

        ret,frame=cap.read()
        if not(ret):
            break

        mirror = cv2.flip(frame, 1)

        gray=cv2.cvtColor(mirror,cv2.COLOR_BGR2GRAY)

        faces_rect = harr_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)

        for (x,y,w,h) in faces_rect:
            cv2.rectangle(mirror,(x,y),(x+w,y+h),(0,255,0),2)

            croped=mirror[y:y+h,x:x+w]

            resize=cv2.resize(croped,(224,224))

            resize=resize.reshape(1,224,224,3)

            pred=model.predict(resize,verbose=0)

            confidence = np.max(pred) * 100

            emotion = emotion_labels[np.argmax(pred)]

            if emotion == 'Sad' and confidence < 70:
                emotion = 'Neutral'

            cv2.putText(mirror,emotion,(x,y-10),
                        cv2.FONT_HERSHEY_PLAIN,1,(0,255,0),2)

        cv2.imshow("webcam", mirror)


        if cv2.waitKey(1) & 0xFF == ord('x'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


model,emotion_labels=model()

video_capture(model,emotion_labels)


