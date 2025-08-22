import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.2)
mp_draw = mp.solutions.drawing_utils

finger_tips = [4, 8, 12, 16, 20]  

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    total_count = 0  

    if result.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(result.multi_hand_landmarks,
                                              result.multi_handedness):

            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                lm_list.append([id, int(lm.x * w), int(lm.y * h)])

            fingers = []

            
            if handedness.classification[0].label == "Right":
                
                if lm_list[finger_tips[0]][1] < lm_list[finger_tips[0] - 1][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)
            else:  
                
                if lm_list[finger_tips[0]][1] > lm_list[finger_tips[0] - 1][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

           
            for tip in finger_tips[1:]:
                if lm_list[tip][2] < lm_list[tip - 2][2]:  
                    fingers.append(1)
                else:
                    fingers.append(0)

            count = fingers.count(1)
            total_count += count

        
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

       
            hand_label = handedness.classification[0].label
            y_offset = 100 if hand_label == "Left" else 180
            cv2.putText(frame, f"{hand_label}: {count}",
                        (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)

    # Show total count
    cv2.rectangle(frame, (0, 0), (250, 80), (0, 0, 0), -1)
    cv2.putText(frame, f"Total: {total_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    cv2.imshow("Finger Counting (Both Hands)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break
    if cv2.getWindowProperty("Finger Counting (Both Hands)", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
