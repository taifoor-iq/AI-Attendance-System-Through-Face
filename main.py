import os
import sqlite3
import csv
from flask import Flask, jsonify, request , render_template
import cv2
import numpy as np
import threading
import queue
from datetime import date, datetime

app = Flask(__name__)

# Database setup
DB = "attendance.db"

def get_db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS students(
        id      INTEGER PRIMARY KEY AUTOINCREMENT,
        roll_no TEXT UNIQUE,
        name    TEXT,
        course  TEXT
    );
    CREATE TABLE IF NOT EXISTS subjects(
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_name TEXT UNIQUE
    );
    CREATE TABLE IF NOT EXISTS enrollments(
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER,
        subject_id INTEGER,
        UNIQUE(student_id, subject_id)
    );
    CREATE TABLE IF NOT EXISTS attendance(
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER,
        subject_id INTEGER,
        date       TEXT,
        time       TEXT,
        UNIQUE(student_id, subject_id, date)
    );
    """)
    conn.commit()
    conn.close()

init_db()
os.makedirs("faces", exist_ok=True)

CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

_cam_queue = queue.Queue()

def run_camera_task(func):
    result_q = queue.Queue()
    _cam_queue.put((func, result_q))
    return result_q.get(timeout=180)

def _do_capture(roll_no, student_name):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return {"success":False,"message":"Camera nahi mila!"}
    count = 0
    try:
        while count < 30:
            ret, frame = cap.read()
            if not ret: continue
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = CASCADE.detectMultiScale(gray, 1.1, 5)
            for (x,y,w,h) in faces:
                face_img = cv2.resize(gray[y:y+h,x:x+w],(200,200))
                face_img = cv2.equalizeHist(face_img)
                cv2.imwrite(f"faces/{roll_no}_{count}.jpg", face_img)
                count += 1
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame,f"Capturing: {count}/30",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
            cv2.putText(frame,student_name,(10,60),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
            cv2.imshow("Face Capture",frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if count > 0:
        return {"success":True,"message":f"{count} images captured for {roll_no}!"}
    return {"success":False,"message":"Face detect nahi hua!"}

@app.route("/api/face/capture/<roll_no>")
def capture_face(roll_no):
    conn = get_db()
    try:
        student = conn.execute("SELECT * FROM students WHERE roll_no=?",(roll_no,)).fetchone()
    finally:
        conn.close()
    if not student:
        return jsonify({"success":False,"message":f"{roll_no} nahi mila!"})
    result = run_camera_task(lambda: _do_capture(roll_no, student["name"]))
    return jsonify(result)
@app.route("/api/face/train")
def train_model():
    conn = get_db()
    try:
        students = conn.execute("SELECT * FROM students").fetchall()
    finally:
        conn.close()
    if not students:
        return jsonify({"success":False,"message":"Koi student nahi!"})
    faces, labels, label_map = [], [], {}
    for idx, s in enumerate(students):
        roll = s["roll_no"]
        label_map[idx] = roll
        for f in os.listdir("faces"):
            if f.startswith(roll+"_") and f.endswith(".jpg"):
                img = cv2.imread(os.path.join("faces",f), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(cv2.resize(img,(200,200)))
                    labels.append(idx)
    if not faces:
        return jsonify({"success":False,"message":"Pehle faces capture karo!"})
    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(faces, np.array(labels))
    model.save("faces/trainer.yml")
    with open("faces/labels.txt","w") as f:
        for k,v in label_map.items():
            f.write(f"{k},{v}\n")
    return jsonify({"success":True,"message":f"Model trained! {len(faces)} images, {len(students)} students."})
EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

def _scan_face(cap, model, labels, expected_roll, timeout=10):
    start = datetime.now()
    consecutive_matches = 0
    REQUIRED_MATCHES = 3
    CONFIDENCE_THRESHOLD = 45

    while (datetime.now()-start).seconds < timeout:
        ret, frame = cap.read()
        if not ret: continue
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray  = cv2.equalizeHist(gray)
        faces = CASCADE.detectMultiScale(gray, 1.1, 5)
        matched_this_frame = False

        for (x,y,w,h) in faces:
            face_img = cv2.resize(gray[y:y+h,x:x+w],(200,200))
            lbl, conf = model.predict(face_img)
            detected  = labels.get(lbl,"Unknown")
            tl = timeout-(datetime.now()-start).seconds

            if detected == expected_roll and conf < CONFIDENCE_THRESHOLD:
                consecutive_matches += 1
                matched_this_frame = True
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                cv2.putText(frame,f"Match {consecutive_matches}/{REQUIRED_MATCHES} (conf:{conf:.0f})",(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
                if consecutive_matches >= REQUIRED_MATCHES:
                    cv2.imshow("Face Scan",frame)
                    cv2.waitKey(500)
                    return True
            else:
                cv2.rectangle(frame,(x,y),(x+w,y+h),(0,0,255),2)
                cv2.putText(frame,f"No match (conf:{conf:.0f})",(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

        if not matched_this_frame:
            consecutive_matches = 0

        tl = timeout-(datetime.now()-start).seconds
        cv2.putText(frame,f"Verifying: {expected_roll} | {tl}s",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,165,255),2)
        cv2.imshow("Face Scan",frame)
        cv2.waitKey(1)
    return False

def _wait_blink(cap, roll_no, timeout=12):
    start = datetime.now()
    eyes_open_count   = 0
    eyes_closed_count = 0
    blink_confirmed   = False
    phase = "waiting_open"

    while (datetime.now()-start).seconds < timeout:
        ret, frame = cap.read()
        if not ret: continue
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = CASCADE.detectMultiScale(gray, 1.1, 5)

        eye_detected = False
        for (x,y,w,h) in faces:
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,140,0),2)
            roi  = gray[y:y+int(h*.55), x:x+w]
            eyes = EYE_CASCADE.detectMultiScale(roi, 1.05, 4, minSize=(15,15), maxSize=(80,80))
            if len(eyes) >= 2:
                eye_detected = True
                break

        if eye_detected:
            if phase == "waiting_open":
                eyes_open_count += 1
                if eyes_open_count >= 4:
                    phase = "eyes_open"
                    eyes_open_count = 0
            elif phase == "eyes_open":
                eyes_open_count += 1
                eyes_closed_count = 0
            elif phase == "eyes_closed":
                blink_confirmed = True
                break
        else:
            if phase == "eyes_open":
                eyes_closed_count += 1
                if eyes_closed_count >= 2:
                    phase = "eyes_closed"
            elif phase == "waiting_open":
                eyes_open_count = 0

        tl = timeout-(datetime.now()-start).seconds
        status_txt = {"waiting_open":"Aankhein dikhao...", "eyes_open":"Ab blink karo!", "eyes_closed":"Aankhein kholna..."}
        cv2.putText(frame, status_txt.get(phase, "BLINK karo!"), (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,165,255), 2)
        cv2.putText(frame, f"{roll_no} | {tl}s", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(frame, "LIVE PERSON VERIFY", (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        cv2.imshow("Blink Verification",frame)
        cv2.waitKey(1)
    return blink_confirmed
def _do_attendance(roll_no, subject_id, student, enrolled, already):
    if already:
        return {"success":True,"status":"already_marked","message":f"{roll_no} aaj already mark tha!"}

    model = cv2.face.LBPHFaceRecognizer_create()
    model.read("faces/trainer.yml")
    labels = {}
    with open("faces/labels.txt") as f:
        for line in f:
            line=line.strip()
            if line:
                k,v=line.split(",")
                labels[int(k)]=v

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return {"success":False,"status":"error","message":"Camera nahi mila!"}
    try:
        matched = _scan_face(cap, model, labels, roll_no, timeout=10)
        if not matched:
            return {"success":False,"status":"face_mismatch","message":f"{roll_no} face match nahi hua!"}
        blinked = _wait_blink(cap, roll_no, timeout=10)
        if not blinked:
            return {"success":False,"status":"blink_failed","message":f"{roll_no} blink detect nahi hua!"}
    finally:
        cap.release()
        cv2.destroyAllWindows()

    conn = get_db()
    try:
        today = date.today().isoformat()
        conn.execute("INSERT OR IGNORE INTO attendance(student_id,subject_id,date,time) VALUES(?,?,?,?)",
                     (student["id"],subject_id,today,datetime.now().strftime("%H:%M:%S")))
        conn.commit()
    finally:
        conn.close()

    return {"success":True,"status":"marked","name":student["name"],"roll":roll_no,
            "message":f"{student['name']} ({roll_no}) mark ho gai!"}

@app.route("/api/attendance/single", methods=["POST"])
def attendance_single():
    data       = request.json or {}
    roll_no    = data.get("roll_no","").strip().upper()
    subject_id = data.get("subject_id")
    if not roll_no or not subject_id:
        return jsonify({"success":False,"message":"roll_no aur subject_id required!"}), 400
    if not os.path.exists("faces/trainer.yml"):
        return jsonify({"success":False,"status":"error","message":"Pehle model train karo!"})

    conn = get_db()
    try:
        student  = conn.execute("SELECT * FROM students WHERE roll_no=?",(roll_no,)).fetchone()
        if not student:
            return jsonify({"success":False,"status":"not_found","message":f"{roll_no} nahi mila!"})
        enrolled = conn.execute("""
            SELECT 1 FROM enrollments e JOIN students s ON s.id=e.student_id
            WHERE s.roll_no=? AND e.subject_id=?
        """,(roll_no,subject_id)).fetchone()
        if not enrolled:
            return jsonify({"success":False,"status":"not_enrolled","message":f"{roll_no} enrolled nahi!"})
        already = conn.execute("""
            SELECT 1 FROM attendance WHERE student_id=? AND subject_id=? AND date=?
        """,(student["id"],subject_id,date.today().isoformat())).fetchone()
        student_dict = dict(student)
    finally:
        conn.close()

    result = run_camera_task(lambda: _do_attendance(roll_no, subject_id, student_dict, enrolled, already))
    return jsonify(result)


@app.route("/api/attendance/report")
def attendance_report():
    subject_id = request.args.get("subject_id", type=int)
    conn = get_db()
    try:
        if subject_id:
            records = conn.execute("""
                SELECT s.roll_no,s.name,s.course,sub.subject_name,a.date,a.time
                FROM attendance a JOIN students s ON a.student_id=s.id
                JOIN subjects sub ON a.subject_id=sub.id WHERE a.subject_id=?
                ORDER BY a.date DESC,a.time DESC
            """,(subject_id,)).fetchall()
        else:
            records = conn.execute("""
                SELECT s.roll_no,s.name,s.course,sub.subject_name,a.date,a.time
                FROM attendance a JOIN students s ON a.student_id=s.id
                JOIN subjects sub ON a.subject_id=sub.id
                ORDER BY a.date DESC,a.time DESC
            """).fetchall()
    finally:
        conn.close()
    data = [dict(r) for r in records]
    csv_file = f"attendance_report_{date.today().isoformat()}.csv"
    with open(csv_file,"w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["Roll No","Name","Course","Subject","Date","Time"])
        for r in data:
            w.writerow([r["roll_no"],r["name"],r["course"],r["subject_name"],r["date"],r["time"]])
    return jsonify({"success":True,"total":len(data),"csv_saved":csv_file,"records":data})

# Student Routes
@app.route("/api/student/register", methods=["POST"])
def register_student():
    data   = request.json or {}
    roll   = data.get("roll_no","").strip()
    name   = data.get("name","").strip()
    course = data.get("course","").strip()
    if not roll or not name or not course:
        return jsonify({"success":False,"message":"All fields required!"}), 400
    conn = get_db()
    try:
        if conn.execute("SELECT id FROM students WHERE roll_no=?",(roll,)).fetchone():
            return jsonify({"success":False,"message":f"{roll} already registered!"})
        conn.execute("INSERT INTO students(roll_no,name,course) VALUES(?,?,?)",(roll,name,course))
        conn.commit()
        return jsonify({"success":True,"message":f"{name} ({roll}) registered!"})
    finally:
        conn.close()

@app.route("/api/students")
def list_students():
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
        return jsonify({"success":True,"students":[dict(r) for r in rows]})
    finally:
        conn.close()
# Subject Routes
@app.route("/api/subject/add", methods=["POST"])
def add_subject():
    data = request.json or {}
    name = data.get("subject_name","").strip()
    if not name:
        return jsonify({"success":False,"message":"Subject name required!"}), 400
    conn = get_db()
    try:
        if conn.execute("SELECT id FROM subjects WHERE subject_name=?",(name,)).fetchone():
            return jsonify({"success":False,"message":f"'{name}' already exists!"})
        conn.execute("INSERT INTO subjects(subject_name) VALUES(?)",(name,))
        conn.commit()
        return jsonify({"success":True,"message":f"Subject '{name}' added!"})
    finally:
        conn.close()
@app.route("/api/subjects")
def list_subjects():
    conn = get_db()
    try:
        rows = conn.execute("SELECT * FROM subjects ORDER BY subject_name").fetchall()
        return jsonify({"success":True,"subjects":[dict(r) for r in rows]})
    finally:
        conn.close()

# Enrollment Routes
@app.route("/api/enroll", methods=["POST"])
def enroll_student():
    data = request.json or {}
    roll = data.get("roll_no","").strip()
    sid  = data.get("subject_id")
    if not roll or not sid:
        return jsonify({"success":False,"message":"roll_no aur subject_id required!"}), 400
    conn = get_db()
    try:
        student = conn.execute("SELECT id FROM students WHERE roll_no=?",(roll,)).fetchone()
        if not student:
            return jsonify({"success":False,"message":f"{roll} nahi mila!"})
        subject = conn.execute("SELECT id,subject_name FROM subjects WHERE id=?",(sid,)).fetchone()
        if not subject:
            return jsonify({"success":False,"message":"Subject nahi mila!"})
        if conn.execute("SELECT id FROM enrollments WHERE student_id=? AND subject_id=?",(student["id"],sid)).fetchone():
            return jsonify({"success":False,"message":f"{roll} already enrolled!"})
        conn.execute("INSERT INTO enrollments(student_id,subject_id) VALUES(?,?)",(student["id"],sid))
        conn.commit()
        return jsonify({"success":True,"message":f"{roll} enrolled in '{subject['subject_name']}'"})
    finally:
        conn.close()

@app.route("/api/enrollments/<int:subject_id>")
def list_enrollments(subject_id):
    conn = get_db()
    try:
        rows = conn.execute("""
            SELECT s.id,s.roll_no,s.name,s.course
            FROM students s JOIN enrollments e ON e.student_id=s.id
            WHERE e.subject_id=? ORDER BY s.name
        """,(subject_id,)).fetchall()
        return jsonify({"success":True,"students":[dict(r) for r in rows]})
    finally:
        conn.close()

@app.route("/")
def home():
    return render_template("index.html")

if __name__ == "__main__":
    print("Server running on http://127.0.0.1:5000")
    app.run(debug=True, host="127.0.0.1", port=5000)