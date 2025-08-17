import tkinter as tk
from tkinter import ttk
import threading
import time
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3

# -----------------------------
# Initialize engines & helpers
# -----------------------------
mp_drawing = mp.solutions.drawing_utils           # drawing utilities
mp_pose = mp.solutions.pose                        # pose solution
engine = pyttsx3.init()                            # TTS engine (offline)

def say_once(text, state, min_gap=2.0):
    """
    Speak 'text' but rate-limit so we don't spam the user.
    'state' keeps track of last spoken phrase and timestamp.
    min_gap (seconds) between two speaks of the same phrase.
    """
    now = time.time()
    if text and (text != state.get("last_text") or (now - state.get("last_time", 0)) > min_gap):
        engine.say(text)
        engine.runAndWait()
        state["last_text"] = text
        state["last_time"] = now

def angle(a, b, c):
    """
    Angle at point b formed by points a-b-c (in degrees).
    Points are [x,y] in normalized coords (0..1).
    """
    a, b, c = np.array(a), np.array(b), np.array(c)
    v1, v2 = a - b, c - b
    ang = np.degrees(np.arctan2(v2[1], v2[0]) - np.arctan2(v1[1], v1[0]))
    ang = abs(ang)
    if ang > 180:
        ang = 360 - ang
    return ang

def L(lm, name):
    """
    Convenience accessor: return [x,y] for a landmark by enum name.
    """
    idx = mp_pose.PoseLandmark[name].value
    return [lm[idx].x, lm[idx].y]

def dist(p, q):
    """ Euclidean distance in normalized image coords. """
    p, q = np.array(p), np.array(q)
    return float(np.linalg.norm(p - q))

# ------------------------------------------
# Pose checkers: return (ok, feedback list)
# ------------------------------------------
def check_warrior2(lm):
    """
    Heuristics for Warrior II:
    - Front knee ~90° (we accept 80..110)
    - Back knee straight ~170..180
    - Both arms horizontal (wrists near shoulder y, elbows straight)
    We don't force left/right; we evaluate both sides and accept either stance.
    """
    feedback = []

    # left chain
    lh, lk, la = L(lm, 'LEFT_HIP'), L(lm, 'LEFT_KNEE'), L(lm, 'LEFT_ANKLE')
    ls, le, lw = L(lm, 'LEFT_SHOULDER'), L(lm, 'LEFT_ELBOW'), L(lm, 'LEFT_WRIST')
    # right chain
    rh, rk, ra = L(lm, 'RIGHT_HIP'), L(lm, 'RIGHT_KNEE'), L(lm, 'RIGHT_ANKLE')
    rs, re, rw = L(lm, 'RIGHT_SHOULDER'), L(lm, 'RIGHT_ELBOW'), L(lm, 'RIGHT_WRIST')

    # knee angles
    lk_ang = angle(lh, lk, la)
    rk_ang = angle(rh, rk, ra)

    # arms straight + horizontal
    l_arm_straight = angle(ls, le, lw) > 165
    r_arm_straight = angle(rs, re, rw) > 165
    l_arm_level = abs(lw[1] - ls[1]) < 0.05 and abs(le[1] - ls[1]) < 0.05
    r_arm_level = abs(rw[1] - rs[1]) < 0.05 and abs(re[1] - rs[1]) < 0.05

    arms_ok = l_arm_straight and r_arm_straight and l_arm_level and r_arm_level

    # Accept either left-front or right-front stance
    left_front_ok  = (80 <= lk_ang <= 110) and (rk_ang >= 165)
    right_front_ok = (80 <= rk_ang <= 110) and (lk_ang >= 165)

    if not arms_ok:
        feedback.append("Extend both arms straight and keep them level with the shoulders.")
    if not (left_front_ok or right_front_ok):
        if lk_ang < 80:  feedback.append("Bend your left knee a bit more.")
        if lk_ang > 110: feedback.append("Straighten your left knee slightly.")
        if rk_ang < 165: feedback.append("Straighten your right back leg.")

    ok = arms_ok and (left_front_ok or right_front_ok)
    if ok:
        feedback = ["Great! Warrior pose looks good."]
    return ok, feedback

def check_tree(lm):
    """
    Tree pose:
    - One leg straight (knee >= 165)
    - Other foot near the standing knee/thigh (ankle close to opposite knee)
    - Hands together above head (wrists above shoulders and wrists close)
    """
    feedback = []

    # landmarks
    ls, rs = L(lm, 'LEFT_SHOULDER'), L(lm, 'RIGHT_SHOULDER')
    lw, rw = L(lm, 'LEFT_WRIST'), L(lm, 'RIGHT_WRIST')
    lk, rk = L(lm, 'LEFT_KNEE'), L(lm, 'RIGHT_KNEE')
    la, ra = L(lm, 'LEFT_ANKLE'), L(lm, 'RIGHT_ANKLE')
    lh, rh = L(lm, 'LEFT_HIP'), L(lm, 'RIGHT_HIP')

    # knee angles (straight leg detection)
    lk_ang = angle(lh, lk, la)
    rk_ang = angle(rh, rk, ra)

    # choose standing leg as the straighter one
    left_standing  = lk_ang >= rk_ang
    stand_knee = lk if left_standing else rk
    lift_ankle = ra if left_standing else la

    # lifted foot near opposite knee/thigh
    foot_to_knee = dist(lift_ankle, stand_knee)

    # hands above shoulders and together
    hands_up = (lw[1] < ls[1]) and (rw[1] < rs[1])
    hands_together = dist(lw, rw) < 0.12

    if not hands_up:
        feedback.append("Raise both hands above your shoulders.")
    if not hands_together:
        feedback.append("Bring your palms together over your head.")
    if lk_ang < 165 and rk_ang < 165:
        feedback.append("Keep one leg straight for balance.")
    if foot_to_knee > 0.15:
        feedback.append("Place the lifted foot on the inner thigh of the standing leg.")

    ok = hands_up and hands_together and (lk_ang >= 165 or rk_ang >= 165) and (foot_to_knee <= 0.15)
    if ok:
        feedback = ["Balanced! Nice Tree pose."]
    return ok, feedback

def check_chair(lm):
    """
    Chair pose:
    - Both knees bent (knee angles ~ 80..120)
    - Hips lowered (hips not too far above knees)
    - Arms raised (wrists above shoulders)
    """
    feedback = []

    ls, rs = L(lm, 'LEFT_SHOULDER'), L(lm, 'RIGHT_SHOULDER')
    lw, rw = L(lm, 'LEFT_WRIST'), L(lm, 'RIGHT_WRIST')
    lh, rh = L(lm, 'LEFT_HIP'), L(lm, 'RIGHT_HIP')
    lk, rk = L(lm, 'LEFT_KNEE'), L(lm, 'RIGHT_KNEE')
    la, ra = L(lm, 'LEFT_ANKLE'), L(lm, 'RIGHT_ANKLE')

    lk_ang = angle(lh, lk, la)
    rk_ang = angle(rh, rk, ra)

    knees_bent = (80 <= lk_ang <= 120) and (80 <= rk_ang <= 120)
    hips_lowered = ((lh[1] - lk[1]) < 0.15) and ((rh[1] - rk[1]) < 0.15)  # hip close to knee height
    arms_up = (lw[1] < ls[1]) and (rw[1] < rs[1])

    if not arms_up:     feedback.append("Raise your arms up.")
    if not knees_bent:  feedback.append("Bend both knees as if sitting back.")
    if not hips_lowered:feedback.append("Lower your hips a little more.")

    ok = arms_up and knees_bent and hips_lowered
    if ok:
        feedback = ["Strong! Chair pose looks correct."]
    return ok, feedback

def check_triangle(lm):
    """
    Triangle pose (side bend variant):
    - Feet apart (ankles far in x)
    - One hand near same-side ankle, other hand high
    """
    feedback = []

    ls, rs = L(lm, 'LEFT_SHOULDER'), L(lm, 'RIGHT_SHOULDER')
    lw, rw = L(lm, 'LEFT_WRIST'), L(lm, 'RIGHT_WRIST')
    la, ra = L(lm, 'LEFT_ANKLE'), L(lm, 'RIGHT_ANKLE')

    feet_apart = abs(la[0] - ra[0]) > 0.35

    left_side = dist(lw, la) < 0.12 and (rw[1] < rs[1])  # left hand to left ankle, right hand up
    right_side = dist(rw, ra) < 0.12 and (lw[1] < ls[1]) # right hand to right ankle, left hand up

    if not feet_apart:
        feedback.append("Widen your stance.")
    if not (left_side or right_side):
        feedback.append("Touch one hand to the ankle and lift the other up.")

    ok = feet_apart and (left_side or right_side)
    if ok:
        feedback = ["Nice stretch! Triangle pose detected."]
    return ok, feedback

def check_mountain_overhead(lm):
    """
    Mountain pose (arms overhead variant):
    - Both legs straight (~>=165 deg)
    - Arms straight up (wrists above shoulders and close together)
    """
    feedback = []

    ls, rs = L(lm, 'LEFT_SHOULDER'), L(lm, 'RIGHT_SHOULDER')
    le, re = L(lm, 'LEFT_ELBOW'), L(lm, 'RIGHT_ELBOW')
    lw, rw = L(lm, 'LEFT_WRIST'), L(lm, 'RIGHT_WRIST')
    lh, rh = L(lm, 'LEFT_HIP'), L(lm, 'RIGHT_HIP')
    lk, rk = L(lm, 'LEFT_KNEE'), L(lm, 'RIGHT_KNEE')
    la, ra = L(lm, 'LEFT_ANKLE'), L(lm, 'RIGHT_ANKLE')

    lk_ang = angle(lh, lk, la)
    rk_ang = angle(rh, rk, ra)

    legs_straight = lk_ang >= 165 and rk_ang >= 165
    elbows_straight = angle(ls, le, lw) > 165 and angle(rs, re, rw) > 165
    wrists_up = lw[1] < ls[1] and rw[1] < rs[1]
    wrists_close = dist(lw, rw) < 0.15

    if not legs_straight:    feedback.append("Straighten your legs.")
    if not elbows_straight:  feedback.append("Straighten your elbows.")
    if not wrists_up:        feedback.append("Raise your arms overhead.")
    if not wrists_close:     feedback.append("Bring your hands closer together.")

    ok = legs_straight and elbows_straight and wrists_up and wrists_close
    if ok:
        feedback = ["Aligned! Mountain pose looks good."]
    return ok, feedback

def check_t_pose(lm):
    """
    T-pose (arms horizontal):
    - Arms straight and level with shoulders
    - Legs can be straight
    """
    feedback = []

    ls, rs = L(lm, 'LEFT_SHOULDER'), L(lm, 'RIGHT_SHOULDER')
    le, re = L(lm, 'LEFT_ELBOW'), L(lm, 'RIGHT_ELBOW')
    lw, rw = L(lm, 'LEFT_WRIST'), L(lm, 'RIGHT_WRIST')

    l_straight = angle(ls, le, lw) > 165
    r_straight = angle(rs, re, rw) > 165
    l_level = abs(lw[1] - ls[1]) < 0.05 and abs(le[1] - ls[1]) < 0.05
    r_level = abs(rw[1] - rs[1]) < 0.05 and abs(re[1] - rs[1]) < 0.05

    if not (l_straight and r_straight): feedback.append("Straighten your arms.")
    if not (l_level and r_level):        feedback.append("Keep arms level with the shoulders.")

    ok = l_straight and r_straight and l_level and r_level
    if ok:
        feedback = ["Perfect T-pose."]
    return ok, feedback

# Map pose name to function and a short instruction shown in GUI
POSES = {
    "Warrior II": (check_warrior2, "Arms wide & level. Front knee ~90°, back leg straight."),
    "Tree": (check_tree, "Stand on one leg. Foot on inner thigh. Palms overhead together."),
    "Chair": (check_chair, "Sit back. Knees bent. Arms raised."),
    "Triangle": (check_triangle, "Feet wide. One hand to ankle, other hand up."),
    "Mountain (Arms Up)": (check_mountain_overhead, "Stand tall. Arms overhead, hands together."),
    "T-Pose": (check_t_pose, "Arms straight out at shoulder height.")
}

# ---------------------------------------
# Camera loop (runs in a background thread)
# ---------------------------------------
stop_flag = False      # set True to stop camera thread

def camera_loop(selected_pose_var):
    global stop_flag
    stop_flag = False

    cap = cv2.VideoCapture(0)  # open default webcam
    speak_state = {"last_text": None, "last_time": 0.0}

    # speed up TTS slightly
    engine.setProperty("rate", 150)

    with mp_pose.Pose(min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:

        while cap.isOpened() and not stop_flag:
            ok, frame = cap.read()
            if not ok:
                break

            # mirror for a more natural experience
            frame = cv2.flip(frame, 1)

            # prepare image for mediapipe
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            # back to BGR for drawing
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            feedback_text = "No person detected"
            to_say = None

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                # draw skeleton
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(66,170,245), thickness=2, circle_radius=2)
                )

                # read current pose choice from GUI
                pose_name = selected_pose_var.get()
                checker, _ = POSES[pose_name]

                # run pose-specific checks
                ok_pose, tips = checker(lm)
                if ok_pose:
                    feedback_text = tips[0]
                    to_say = tips[0]
                    color = (0, 200, 0)
                else:
                    # show first 1–2 hints on screen, speak the first
                    feedback_text = " | ".join(tips[:2]) if tips else "Adjust your posture"
                    to_say = tips[0] if tips else "Adjust your posture"
                    color = (0, 0, 255)

                # voice (rate limited)
                say_once(to_say, speak_state, min_gap=2.5)

            # put feedback overlay
            cv2.putText(image, f"Pose: {selected_pose_var.get()}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(image, feedback_text,
                        (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
            cv2.putText(image, "Press 'q' to close video",
                        (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1, cv2.LINE_AA)

            # show window
            cv2.imshow("Yoga Pose Detection", image)

            # keyboard quit
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    # cleanup
    cap.release()
    cv2.destroyAllWindows()

# ----------------------
# Tkinter GUI
# ----------------------
def start_camera():
    """Start the camera thread."""
    start_btn.config(state="disabled")
    stop_btn.config(state="normal")
    threading.Thread(target=camera_loop, args=(pose_var,), daemon=True).start()

def stop_camera():
    """Signal the camera thread to stop."""
    global stop_flag
    stop_flag = True
    start_btn.config(state="normal")
    stop_btn.config(state="disabled")

def on_pose_change(event=None):
    """When user selects a pose, update instructions label."""
    _, tips = POSES[pose_var.get()]
    tips_var.set("Tips: " + tips)

# Build the main window
root = tk.Tk()
root.title("Yoga Pose Coach")
root.geometry("520x240")

# Pose selector
pose_var = tk.StringVar(value="Warrior II")
pose_label = tk.Label(root, text="Choose Pose:", font=("Segoe UI", 11))
pose_label.pack(pady=(12, 2))
pose_menu = ttk.Combobox(root, textvariable=pose_var, state="readonly",
                         values=list(POSES.keys()), width=28)
pose_menu.pack()
pose_menu.bind("<<ComboboxSelected>>", on_pose_change)

# Tips label
tips_var = tk.StringVar()
on_pose_change()  # initialize with default pose tips
tips_lbl = tk.Label(root, textvariable=tips_var, wraplength=480, justify="center")
tips_lbl.pack(pady=10)

# Buttons
button_frame = tk.Frame(root)
button_frame.pack(pady=8)

start_btn = tk.Button(button_frame, text="Start Camera", width=16, command=start_camera, bg="#2e7d32", fg="white")
start_btn.grid(row=0, column=0, padx=6)

stop_btn = tk.Button(button_frame, text="Stop Camera", width=16, command=stop_camera, state="disabled", bg="#c62828", fg="white")
stop_btn.grid(row=0, column=1, padx=6)

quit_btn = tk.Button(root, text="Quit App", command=lambda: (stop_camera(), root.destroy()))
quit_btn.pack(pady=6)

# Start GUI loop
root.mainloop()
