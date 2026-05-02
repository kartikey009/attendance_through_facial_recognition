Attendance System Using Facial Recognition

This project is an automated attendance system that uses deep learning and computer vision to identify individuals and record attendance in real time. It replaces manual processes with a fast, contactless, and reliable solution.

The system performs face detection using YOLOv8 from Ultralytics, enabling efficient detection even in dynamic environments. Detected faces are passed through an ArcFace-based model (Buffalo) to generate high-quality facial embeddings. These embeddings are compared with stored user embeddings using cosine similarity to determine identity. When the similarity score crosses a defined threshold, the system marks attendance along with date and time.



🔹 Features

    Real-time face detection with YOLOv8
    High-accuracy recognition using ArcFace (Buffalo model)
    Cosine similarity-based matching
    Automated attendance logging with timestamps
    Reduces manual effort and prevents proxy attendance
    
🔹 Tech Stack
  
    Python
    OpenCV
    YOLOv8 (Ultralytics)
    ArcFace (Buffalo model)
    NumPy, Pandas
    
🔹 Use Cases

    Schools and colleges
    Offices and workplaces
    Access control systems
🔹 Project Workflow

    Capture live video stream
    Detect faces using YOLOv8 / OpenCV SSD
    Extract embeddings using ArcFace (Buffalo_L)
    Compare embeddings using cosine similarity
    Mark attendance with date & time
 🔹 Model Files & Downloads
 
    ✅ YOLOv8 Face Detection
        👉 https://github.com/ultralytics/ultralytics
        YOLOv8 Face reference
        👉 https://github.com/derronqi/yolov8-face

    ✅ ArcFace (Buffalo_L – InsightFace)
    
        Required ONNX files:
        
        Face Detection Model (det_10g.onnx)
        👉 https://github.com/deepinsight/insightface/tree/master/model_zoo
        Face Recognition Model (w600k_r50.onnx)
        👉 https://github.com/deepinsight/insightface/tree/master/model_zoo
        
        👉 Download buffalo_l package which includes both models.
    
    ✅ OpenCV SSD (Optional)
        deploy.prototxt
        👉 https://github.com/opencv/opencv/blob/master/samples/dnn/face_detector/deploy.prototxt
        res10_300x300_ssd_iter_140000.caffemodel
        👉 https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel
