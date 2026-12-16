"""Télécharge le détecteur DNN léger d'OpenCV (ResNet-10 + SSD, Caffe)."""
import pathlib
import urllib.request

DIR = pathlib.Path(__file__).parent / "models"
FILES = {
    "deploy.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "res10_300x300_ssd_iter_140000_fp16.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20180205_fp16/res10_300x300_ssd_iter_140000_fp16.caffemodel",
}

DIR.mkdir(exist_ok=True)
for name, url in FILES.items():
    dest = DIR / name
    if not dest.exists():
        print("download", name)
        urllib.request.urlretrieve(url, dest)
print("OK ->", DIR)
