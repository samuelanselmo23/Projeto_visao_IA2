from ultralytics import YOLO

# Carrega um modelo base para treinar
model = YOLO("yolov8n.pt")  # ou yolov8s.pt se quiser mais qualidade

# Treina o modelo com o dataset
results = model.train(
    data="dataset/VisFHObots02.v1i.yolov8/data.yaml",
    epochs=100,
    imgsz=640,
    batch=8
)


print("Treinamento concluído!")
