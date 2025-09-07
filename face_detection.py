import numpy as np 
import cv2
# from final_encoding import *

def detect(path):
    # Load the pre-trained face detection model
    facedetect = cv2.CascadeClassifier(r'haarcascade_frontalface_default.xml')
    
    # Open camera or video file (path can be webcam(0) or file)
    cam = cv2.VideoCapture(path)
    sampleNum = 0   # Counter for saving face images

    while(True):
        # Read each frame from camera/video
        ret, img = cam.read()
        
        # Convert frame to grayscale (better for detection)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces in the frame
        faces = facedetect.detectMultiScale(gray, 1.3, 5)

        # Loop through each detected face
        for(x, y, w, h) in faces:
            sampleNum += 1  # Increase face count
            # Save the cropped face into dataset folder
            cv2.imwrite('dataset/' + str(sampleNum) + '.jpg', gray[y:y+h, x:x+w])
            
            # Draw a rectangle around the face
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            cv2.waitKey(1)  # Small delay
        
        # Show the video with face detection
        cv2.imshow('face', img)
        cv2.waitKey(1)

        # Stop after collecting 100 face samples
        if(sampleNum > 100):
            break

    # Release camera and close windows
    cam.release()
    cv2.destroyAllWindows()
