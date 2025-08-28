import cv2
import time
import torch
from ultralytics import YOLO

# ------------------ CONFIG ------------------
MODEL_PATH = "yolov8l.pt"
CONF_THRESHOLD = 0.45
IOU_THRESHOLD = 0.45
CAM_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# أسماء الفواكه/الخضرة المعروفة (COCO فيه هاد الخمسة)
FRUIT_VEG_NAMES = {
    "banana", "apple", "orange", "broccoli", "carrot"
}
# إذا عندك موديل مُدرّب على أصناف أخرى، زِدها هنا:
# FRUIT_VEG_NAMES |= {"mango", "grape", "pineapple", "strawberry", "tomato", ...}
# --------------------------------------------

def get_class_ids_by_names(model, wanted_names):
    # خذ خريطة الأسماء من الموديل وخدم بالأحرف الصغيرة
    name_map = getattr(model, "names", None)
    if name_map is None:
        name_map = getattr(model.model, "names", None)
    if name_map is None:
        return None  # خليها None = بلا تصفية

    lower_map = {i: str(n).lower() for i, n in name_map.items()}
    ids = [i for i, n in lower_map.items() if n in {w.lower() for w in wanted_names}]
    print(f"[INFO] Filtering classes: {[(i, lower_map[i]) for i in ids]}")
    return ids if ids else None  # إذا ما لقا حتى واحد، غادي يعرض الكل
# --------------------------------------------

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")

    model = YOLO(MODEL_PATH)
    model.to(device)

    # وجد لائحة الكلاسات للفواكه/الخضرة بناءً على أسماء الموديل
    filter_classes = get_class_ids_by_names(model, FRUIT_VEG_NAMES)

    # قاعدة بيانات السعرات (لكل 100غ)
    calories_db = {
        "banana": 89,
        "apple": 52,
        "orange": 47,
        "broccoli": 34,
        "carrot": 41
    }

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {CAM_INDEX}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    prev = time.time()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Frame grab failed, retrying...")
                continue

            results = model.predict(
                source=frame,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                classes=filter_classes,   # None => يعرض الكل إذا ما لقا حتى كلاس
                device=device,
                half=(device == "cuda"),
                verbose=False
            )

            plotted = results[0].plot()

            now = time.time()
            dt = now - prev
            prev = now
            if dt > 0:
                fps = 0.9*fps + 0.1*(1.0/dt) if fps > 0 else 1.0/dt

            # حساب السعرات وإضافة النص فوق
            for result in results:
                boxes = result.boxes.xyxy
                classes = result.boxes.cls
                for box, cls in zip(boxes, classes):
                    class_name = model.names[int(cls)].lower()
                    if class_name in calories_db:
                        box_area = (box[2] - box[0]) * (box[3] - box[1])
                        calories = (box_area / 10000) * calories_db[class_name]  # تقدير بسيط
                        y_position = int(box[1]) - 30  # وضع النص فوق الـ box
                        cv2.putText(plotted, f"{calories:.2f} cal",
                                  (int(box[0]), y_position),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            cv2.putText(plotted, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("Fruit & Veg Detector (YOLOv8)", plotted)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()