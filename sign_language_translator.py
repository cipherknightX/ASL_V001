import cv2
import mediapipe as mp
import time
import math
import numpy as np
import pyttsx3
import json
import os

class HandDetector:
    """
    Detects hands and extracts landmarks using MediaPipe.
    """
    def __init__(self, mode=False, maxHands=1, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils

    def find_hands(self, img, draw=True):
        """Finds hands in an image and draws landmarks."""
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    def find_position(self, img, handNo=0, draw=True):
        """Returns a list of landmarks coordinates."""
        lmList = []
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]
            for id, lm in enumerate(myHand.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
        return lmList

class GestureClassifier:
    """
    One-Shot Learning Classifier using Normalized Distance Matching.
    """
    def __init__(self, model_path="gesture_model.json"):
        self.model_path = model_path
        self.templates = {}  # { "A": [[x1,y1], ...], "B": ... }
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'r') as f:
                    self.templates = json.load(f)
                print(f"Loaded {len(self.templates)} gestures.")
            except Exception as e:
                print(f"Error loading model: {e}")
                self.templates = {}

    def save_model(self):
        try:
            with open(self.model_path, 'w') as f:
                json.dump(self.templates, f)
            print("Model saved.")
        except Exception as e:
            print(f"Error saving model: {e}")

    def normalize_landmarks(self, lmList):
        """Normalizes landmarks to be invariant to scale and translation."""
        if not lmList:
            return []
        
        points = np.array([p[1:] for p in lmList], dtype=float)
        wrist = points[0]
        points -= wrist
        max_dist = np.max(np.linalg.norm(points, axis=1))
        if max_dist > 0:
            points /= max_dist
        return points.tolist()

    def train(self, label, lmList):
        """Learns a new gesture."""
        if not lmList:
            return False   
        normalized = self.normalize_landmarks(lmList)
        self.templates[label] = normalized
        self.save_model()
        return True

    def predict(self, lmList, threshold=0.2):
        """Finds closest match."""
        if not lmList or not self.templates:
            return "Unknown", 0.0

        input_vec = np.array(self.normalize_landmarks(lmList))
        best_label = "Unknown"
        best_score = float('inf')

        for label, template in self.templates.items():
            template_vec = np.array(template)
            dist = np.mean(np.linalg.norm(input_vec - template_vec, axis=1))
            if dist < best_score:
                best_score = dist
                best_label = label

        # Heuristic confidence
        confidence = max(0, (1 - (best_score / 0.3))) * 100
        if best_score > threshold:
            return "Unknown", confidence
            
        return best_label, confidence

class WordPredictor:
    """
    Simple prefix-based word prediction.
    """
    def __init__(self):
        # Top common English words for demo purposes
        self.common_words = [
            "THE", "HELLO", "WORLD", "WHAT", "IS", "YOUR", "NAME", "HOW", "ARE", "YOU",
            "GOOD", "MORNING", "EVENING", "THANKS", "THANK", "WELCOME", "PLEASE",
            "AVAILABLE", "ABOUT", "AFTER", "AGAIN", "ALWAYS", "BECAUSE", "BEFORE",
            "BETWEEN", "BUSINESS", "CHANGE", "CHILDREN", "COMPANY", "CONTROL",
            "COUNTRY", "COURSE", "DECISION", "DEVELOP", "DEVELOPMENT", "DIFFERENT",
            "EDUCATION", "EXAMPLE", "EXPERIENCE", "FAMILY", "FOLLOW", "FOLLOWING",
            "FRIEND", "GENERAL", "GOVERNMENT", "GROUP", "GROWTH", "HAPPEN", "HEALTH",
            "HISTORY", "IMPORTANT", "INCLUDE", "INCLUDING", "INFORMATION", "INTEREST",
            "LANGUAGE", "LEARN", "LETTER", "LEVEL", "LITTLE", "MARKET", "MASTER",
            "MEANING", "MEMBER", "MESSAGE", "METHOD", "MILLION", "MINUTE", "MODEL",
            "MOMENT", "MONEY", "MONTH", "MOTHER", "MOVEMENT", "NATIONAL", "NATURE",
            "NUMBER", "OFFICE", "OFFICER", "OFFICIAL", "OFTEN", "OPERATION", "OPTION",
            "ORGANIZATION", "OTHER", "PARTY", "PEOPLE", "PERIOD", "PERSON", "PERSONAL",
            "PHONE", "PICTURE", "PLACE", "POINT", "POLICE", "POLICY", "POLITICAL",
            "POSITION", "POWER", "PRACTICE", "PRESIDENT", "PRICE", "PRIVATE",
            "PROBABLY", "PROBLEM", "PROCESS", "PROGRAM", "PROJECT", "PUBLIC", "QUESTION",
            "RESULT", "RETURN", "RIGHT", "SCHOOL", "SECOND", "SECTION", "SECURITY",
            "SERVICE", "SHORT", "SHOULD", "SITUATION", "SOCIETY", "SOMETHING", "SPECIAL",
            "START", "STATE", "STORY", "STREET", "STUDENT", "STUDY", "SUPPORT", "SYSTEM",
            "TEACHER", "THEIR", "THESE", "THING", "THINK", "THOSE", "THOUGH", "THOUGHT",
            "THREE", "THROUGH", "TODAY", "TOGETHER", "UNDER", "UNDERSTAND", "UNION",
            "UNITED", "UNIVERSITY", "UNTIL", "VALUE", "VOICE", "WATER", "WHERE", "WHICH",
            "WHILE", "WHITE", "WHOLE", "WITHIN", "WITHOUT", "WOMAN", "WORKER", "WORLD",
            "WRITE", "WRITER", "WRONG", "YEARS", "YOUNG"
        ]
        self.common_words.sort()

    def get_suggestion(self, current_word):
        """Returns the first matching word that starts with current_word."""
        if not current_word:
            return ""
        
        cw = current_word.upper()
        for word in self.common_words:
            if word.startswith(cw) and len(word) > len(cw):
                return word
        return ""

class SmartUI:
    """
    Modern 'Glassmorphism' HUD.
    """
    def draw_overlay(self, img, x, y, w, h, color=(50, 50, 50), alpha=0.6):
        """Draws a semi-transparent rectangle."""
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y), (x + w, y + h), color, cv2.FILLED)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    def draw_progress_bar(self, img, x, y, w, h, percentage, color=(0, 255, 0)):
        """Draws a sleek progress bar."""
        # Background
        cv2.rectangle(img, (x, y), (x + w, y + h), (30, 30, 30), cv2.FILLED)
        # Foreground
        fill_w = int(w * (percentage / 100))
        cv2.rectangle(img, (x, y), (x + fill_w, y + h), color, cv2.FILLED)
        # Border
        cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)

    def draw_hud(self, img, mode, prediction, confidence, sentence, suggestion):
        h, w, c = img.shape
        
        # 1. Top Bar (Status)
        self.draw_overlay(img, 0, 0, w, 60, (20, 20, 20), 0.8)
        
        mode_text = f"MODE: {mode.upper()}"
        mode_color = (0, 255, 255) if mode == 'Learning' else (255, 200, 0)
        cv2.putText(img, mode_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, mode_color, 2)
        
        # 2. Confidence Indicator (Top Right)
        if mode == 'Predicting':
            bar_w = 200
            self.draw_progress_bar(img, w - bar_w - 20, 20, bar_w, 20, confidence)
            cv2.putText(img, f"{int(confidence)}%", (w - bar_w - 80, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # 3. Main Sentence Input (Bottom)
        self.draw_overlay(img, 0, h - 80, w, 80, (10, 10, 10), 0.85)

        # Draw the sentence so far
        cv2.putText(img, sentence, (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Draw Suggestion (Ghost text)
        if suggestion and mode == 'Predicting':
            # Calculate width of existing sentence to place suggestion correctly
            # Simplified: just showing suggestion next to it might be tricky with variable fonts
            # Let's show suggestion in a specific box or color
            
            # Simple approach: append suggestion to string conceptually
            # Actually, let's just draw the suggestion in grey right after the text if possible
            # Or simplified: Show "TAB: <SUGGESTION>" in a helper box
            
            sug_text = f"TAB: {suggestion}"
            cv2.putText(img, sug_text, (w - 300, h - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 255), 2)

        # 4. Floating Prediction Box (Center Screen or Near Hand) - Done in main loop with bounding box
        
        # 5. Instructions
        instr = " 'L': Learn | 'P': Predict | 'Space': Space | 'TAB': Autocomplete | 'Enter': Speak"
        cv2.putText(img, instr, (20, h - 65), cv2.FONT_HERSHEY_PLAIN, 1, (150, 150, 150), 1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Set Resolution for better UI
    cap.set(3, 1280)
    cap.set(4, 720)

    detector = HandDetector(detectionCon=0.8)
    classifier = GestureClassifier()
    predictor = WordPredictor()
    ui = SmartUI()
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)

    mode = 'Predicting'
    sentence = ""
    last_word_fragment = "" # Track for autocomplete
    last_char = ""
    hold_start_time = 0
    HOLD_THRESHOLD = 1.5  # Reduced to 1.5s as requested
    
    current_suggestion = ""

    print("Starting AI Sign Language Translator v2.0...")

    while True:
        success, img = cap.read()
        if not success:
            continue

        img = cv2.flip(img, 1)
        img = detector.find_hands(img)
        lmList = detector.find_position(img, draw=False)
        
        current_prediction = "Unknown"
        current_confidence = 0.0
        
        # Hand Logic
        if len(lmList) != 0:
            # Bounding Box
            x_vals = [lm[1] for lm in lmList]
            y_vals = [lm[2] for lm in lmList]
            pad = 20
            bbox = (min(x_vals)-pad, min(y_vals)-pad, 
                    max(x_vals)-min(x_vals)+2*pad, max(y_vals)-min(y_vals)+2*pad)
            
            # Draw Fancy Box
            cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[0]+bbox[2], bbox[1]+bbox[3]), (255, 0, 255), 2)

            if mode == 'Predicting':
                current_prediction, current_confidence = classifier.predict(lmList)
                
                # Floating Label
                label_color = (0, 255, 0) if current_confidence > 50 else (0, 0, 255)
                cv2.putText(img, f"{current_prediction} {int(current_confidence)}%", 
                           (bbox[0], bbox[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 1, label_color, 2)

                # Append Logic
                if current_prediction != "Unknown" and current_confidence > 75:
                    if current_prediction == last_char:
                        hold_time = time.time() - hold_start_time
                        
                        # Draw Hold Progress (Circular or Bar)
                        progress = min(1.0, hold_time / HOLD_THRESHOLD)
                        if progress > 0.1:
                            # Draw a small progress bar above the bounding box
                            bar_x, bar_y = bbox[0], bbox[1] - 30
                            bar_w = bbox[2]
                            bar_h = 10
                            cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), cv2.FILLED)
                            cv2.rectangle(img, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + bar_h), (0, 255, 255), cv2.FILLED)

                        if hold_time > HOLD_THRESHOLD:
                            sentence += current_prediction
                            last_word_fragment += current_prediction
                            last_char = "" 
                            engine.say(current_prediction)
                            engine.runAndWait()
                            # Visual Feedback
                            cv2.rectangle(img, (0,0), (img.shape[1], img.shape[0]), (0,255,0), 6)
                    else:
                        last_char = current_prediction
                        hold_start_time = time.time()
                else:
                    last_char = ""
                    hold_start_time = time.time()

        # Update Suggestion
        words = sentence.split(" ")
        if words:
            last_fragment = words[-1]
            current_suggestion = predictor.get_suggestion(last_fragment)
        else:
            current_suggestion = ""

        # Keyboard Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('l'):
            mode = 'Learning'
        elif key == ord('p'):
            mode = 'Predicting'
        elif key == 9: # TAB
            if current_suggestion:
                # Replace last fragment with the full suggestion
                words = sentence.split(" ")
                words[-1] = current_suggestion + " " # Add space after auto-complete
                sentence = " ".join(words)
                sentence = sentence.strip() + " " # Ensure trailing space
                engine.say(current_suggestion)
                engine.runAndWait()
        elif key == 32: # Space
            sentence += " "
        elif key == 8: # Backspace
            sentence = sentence[:-1]
        elif key == 13: # Enter
            # Debugging Speech
            text_to_speak = sentence.strip()
            if text_to_speak:
                print(f"DEBUG: Speaking '{text_to_speak}'")
                engine.say(text_to_speak)
                engine.runAndWait()
                sentence = ""
            else:
                print("DEBUG: Sentence is empty, nothing to speak.")
        elif mode == 'Learning' and len(lmList) > 0:
            if 65 <= key <= 90 or 97 <= key <= 122:
                char = chr(key).upper()
                classifier.train(char, lmList)
                cv2.putText(img, f"SAVED: {char}", (300, 300), 
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                cv2.imshow("Sign Language Translator", img)
                cv2.waitKey(500)

        # Draw HUD interface
        ui.draw_hud(img, mode, current_prediction, current_confidence, sentence, current_suggestion)
        
        cv2.imshow("Sign Language Translator", img)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
