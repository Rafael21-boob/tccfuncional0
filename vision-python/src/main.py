import cv2
import numpy as np
import mss
import requests
import os
import sys
import traceback
from datetime import datetime
from pyzbar.pyzbar import decode

API_URL = "http://localhost:3000/api/leituras"
EMPRESA_ID = os.getenv("EMPRESA_ID")


def safe_print(*args):
    try:
        texto = " ".join(str(arg) for arg in args)
        print(texto.encode("ascii", errors="replace").decode("ascii"), flush=True)
    except Exception:
        pass


if not EMPRESA_ID:
    safe_print("ERRO: EMPRESA_ID nao foi informado pelo backend.")
    sys.exit(1)

safe_print("Empresa selecionada:", EMPRESA_ID)
safe_print("Captura iniciada. Pressione ESC para sair.")

ultimo_qr = None

with mss.mss() as sct:
    monitor = sct.monitors[1]

    try:
        while True:
            screenshot = sct.grab(monitor)
            frame = cv2.cvtColor(np.array(screenshot), cv2.COLOR_BGRA2BGR)

            altura, largura, _ = frame.shape

            x1 = int(largura * 0.10)
            y1 = int(altura * 0.10)
            x2 = int(largura * 0.90)
            y2 = int(altura * 0.90)

            recorte = frame[y1:y2, x1:x2]

            recorte_ampliado = cv2.resize(
                recorte,
                None,
                fx=1.8,
                fy=1.8,
                interpolation=cv2.INTER_CUBIC
            )

            gray = cv2.cvtColor(recorte_ampliado, cv2.COLOR_BGR2GRAY)

            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            gray_equalized = clahe.apply(gray)

            kernel = np.array([
                [0, -1, 0],
                [-1, 5, -1],
                [0, -1, 0]
            ])

            sharp = cv2.filter2D(gray_equalized, -1, kernel)

            qr_codes = decode(sharp)
            imagem_exibicao = sharp

            if not qr_codes:
                qr_codes = decode(gray_equalized)
                imagem_exibicao = gray_equalized

            if not qr_codes:
                _, thresh_bin = cv2.threshold(
                    sharp,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
                qr_codes = decode(thresh_bin)
                imagem_exibicao = thresh_bin

            data = None

            if qr_codes:
                qr = qr_codes[0]
                data = qr.data.decode("utf-8", errors="replace")

                x, y, w, h = qr.rect
                cv2.rectangle(
                    recorte_ampliado,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            if data:
                texto_tela = data[:30].encode("ascii", errors="replace").decode("ascii")

                cv2.putText(
                    frame,
                    f"Lido: {texto_tela}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                if data != ultimo_qr:
                    ultimo_qr = data

                    safe_print("QR Detectado:", data)

                    payload = {
                        "empresa_id": int(EMPRESA_ID),
                        "codigo_qr": data,
                        "local_lido": "DRONE",
                        "status": "lido",
                        "timestamp": datetime.now().isoformat()
                    }

                    try:
                        response = requests.post(API_URL, json=payload, timeout=3)
                        safe_print("Enviado para API:", response.status_code, response.text)
                    except Exception as e:
                        safe_print("Erro API:", e)

            cv2.imshow("Monitoramento - ESC para sair", frame)
            cv2.imshow("Filtro de Processamento", imagem_exibicao)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    except Exception:
        traceback.print_exc()

cv2.destroyAllWindows()