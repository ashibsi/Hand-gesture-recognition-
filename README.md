# Hand-gesture-recognition-
Hand gesture recognition capturing the gesture for data collection and the using that data to train model for real time hand  gesture recognition.  Recognition part is still little janky.


After installing all the dependencies.


To collect the data for gesture use following commmand:
Command:
```python
python collect_gestures.py --label A --count 200 --outfile gesture_data.csv
``` 

Here   -A can be replaced with the name of gesture.
       - count number can be changed the more number of data bettter trained model.
       - similar gesture name can be added after outfile to get to naem data file
       Eg:  python collect_gestures.py --label stop --count 1 --outfile peace_gesture_data.csv

once the command is  given a window will pop up to collect data. place your hand in front of the camera and press SPACE to capture the frame and it's data.Live video frames are captured through a webcam and processed using MediaPipe, which accurately detects the hand and extracts 21 landmark points corresponding to the wrist, fingers, and joints. For accurate data prediction 100-200 or more frames for each gestures are collected.

To train the model use the following command
Command:
```python
python train_and_run.py --csv gesture_data.csv --model gesture_model.joblib
```

   - Replace the name accoring to the gesture you have used to collect the data.
   - you have to do this step for every gesture.
 Or you can just save all the date in a single outfile to save the hastle.
