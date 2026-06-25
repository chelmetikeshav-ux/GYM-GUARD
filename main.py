import cv2
import time
import os
import tempfile
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import streamlit as st
import numpy as np
from ultralytics import YOLO

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="GymGuard AI", layout="wide")

# Create evidence folder safely using relative paths
from pathlib import Path
evidence_dir = Path("evidence")
evidence_dir.mkdir(parents=True, exist_ok=True)

# --- 2. SIDEBAR CONTROLS ---
st.sidebar.header("⚙️ Surveillance Settings")
input_source = st.sidebar.radio("Source:", ["Upload Video File", "Live Webcam (Local Only)"])
conf_threshold = st.sidebar.slider("AI Confidence", 0.2, 1.0, 0.4)

st.sidebar.markdown("---")
st.sidebar.header("📨 Manager Notification Settings")
manager_email = st.sidebar.text_input("Manager's Email Address", "manager@gym.com")

# --- 3. HELPER FUNCTIONS ---
def check_overlap(box_a, box_b):
    center_x = int((box_a[0] + box_a[2]) / 2)
    center_y = int((box_a[1] + box_a[3]) / 2)
    return (box_b[0] < center_x < box_b[2]) and (box_b[1] < center_y < box_b[3])

def send_email_alert(recipient_email, timestamp):
    """Sends an email notification to the manager."""
    # Settings for your automated system mail routing account
    sender_email = "paxton7666@gmail.com" 
    sender_password = "sufo nawe yjnh zdhn"  # Your 16-digit Google App Password
    
    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = recipient_email
    msg['Subject'] = "🚨 GymGuard Alert: Equipment Abandoned!"
    
    body = f"Hello Manager,\n\nOur GymGuard AI has detected un-racked equipment left abandoned by a user at {timestamp}.\n\nPlease check the local 'evidence' folder for the snapshot tracking this session.\n\nBest,\nGymGuard Bot"
    msg.attach(MIMEText(body, 'plain'))
    
    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        text = msg.as_string()
        server.sendmail(sender_email, recipient_email, text)
        server.quit()
        return True
    except Exception as e:
        print(f"Failed to send email notification: {e}")
        return False

# --- 4. MAIN LOGIC ENGINE ---
def main():
    st.title("🏋️ GymGuard: Email-Linked Etiquette Monitor")
    
    col1, col2 = st.columns([0.7, 0.3])
    with col2:
        st.subheader("📋 Status Log")
        status_log = st.empty()
        
    with col1:
        st.subheader("Live Analysis")
        model = YOLO("yolov8n.pt") 
        cap = None

        if input_source == "Upload Video File":
            uploaded_file = st.file_uploader("Upload test video...", type=['mp4', 'mov', 'avi'])
            if uploaded_file:
                tfile = tempfile.NamedTemporaryFile(delete=False) 
                tfile.write(uploaded_file.read())
                cap = cv2.VideoCapture(tfile.name)
        elif input_source == "Live Webcam (Local Only)":
            if st.button("Start Webcam"):
                cap = cv2.VideoCapture(0)

        if cap:
            st_frame = st.empty()
            violation_start_time = None
            violation_threshold = 3.0  
            cooldown_active = False    
            
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    st.info("End of video stream.")
                    break

                frame = cv2.resize(frame, (720, 480))
                safe_zone = [50, 100, 350, 400] 

                person_detected = False
                weight_detected = False
                weight_unsafe = False       
                
                results = model.track(frame, conf=conf_threshold, persist=True, verbose=False)
                
                if results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                    class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
                    names = model.names 
                    
                    for box, cls in zip(boxes, class_ids):
                        obj_name = names[cls]
                        if obj_name == "person":
                            person_detected = True
                            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                        else:
                            weight_detected = True
                            if not check_overlap(box, safe_zone):
                                weight_unsafe = True
                                color = (0, 0, 255)
                            else:
                                color = (0, 255, 0)
                            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)

                # --- THE "JUDGE" LOGIC BLOCK ---
                if weight_detected and weight_unsafe and not person_detected:
                    if violation_start_time is None:
                        violation_start_time = time.time()
                    
                    elapsed_time = time.time() - violation_start_time
                    countdown = violation_threshold - elapsed_time
                    
                    if countdown <= 0:
                        cv2.putText(frame, "VIOLATION CONFIRMED!", (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                        status_log.error("🚨 ALERT: Weight abandoned by user!")
                        
                        if not cooldown_active:
                            readable_time = time.strftime("%H:%M:%S")
                            timestamp = time.strftime("%Y%m%d-%H%M%S")
                            filename = f"evidence/violation_{timestamp}.jpg"
                            
                            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                            cv2.imwrite(filename, bgr_frame)
                            
                            # TRIGGER EMAIL NOTIFICATION TO MANAGER
                            if manager_email:
                                with st.spinner("Dispatching Email to Manager..."):
                                    sent = send_email_alert(manager_email, readable_time)
                                    if sent:
                                        status_log.success(f"📧 Email alert sent to {manager_email}!")
                            
                            cooldown_active = True
                    else:
                        cv2.putText(frame, f"ABANDONMENT TIMER: {countdown:.1f}s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
                        status_log.warning(f"⚠️ User Left! Checking... {countdown:.1f}s")
                
                else:
                    violation_start_time = None
                    cooldown_active = False
                    
                    if person_detected and weight_unsafe:
                        status_log.info("👀 Weight un-racked, but User is present (Active Use).")
                    elif not weight_unsafe:
                        status_log.success("✅ Area Safe (Weights Racked)")

                zone_color = (0, 0, 255) if weight_unsafe else (0, 255, 0)
                cv2.rectangle(frame, (safe_zone[0], safe_zone[1]), (safe_zone[2], safe_zone[3]), zone_color, 2)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                st_frame.image(frame_rgb, channels="RGB")

            cap.release()

if __name__ == "__main__":
    main()


    #sufo nawe yjnh zdhn