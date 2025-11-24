from ultralytics import YOLO
import cv2

# Caminho do modelo treinado
MODEL_PATH = "runs/detect/train11/weights/best.pt"

def main():
    # Carrega o modelo YOLO treinado
    print("Carregando modelo...")
    model = YOLO(MODEL_PATH)

    # Inicia webcam
    print("Abrindo webcam...")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Erro: Webcam não encontrada!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao capturar frame.")
            break

        # Realiza a inferência
        results = model(frame, stream=True)

        # Desenha as detecções
        for r in results:
            frame = r.plot()

        # Exibe na tela
        cv2.imshow("Detecção YOLO - Webcam", frame)

        # Sai com tecla Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
