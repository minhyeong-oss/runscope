import hmac
import math
import os
from pathlib import Path
from pairing import pairing_key
import tempfile
import threading
from flask import Flask, jsonify, render_template, request
from analyze import analyze

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=300*1024*1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
key = pairing_key()
busy = threading.Lock()


@app.after_request
def private_response(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/")
def home():
    return render_template("index.html", paired=paired_browser())


def paired_browser():
    return hmac.compare_digest(request.cookies.get("runscope_pair", "").encode(), key.encode())


@app.post("/forget")
def forget():
    if request.headers.get("X-RunScope-Browser") != "1":
        return "", 403
    response = jsonify(ok=True)
    response.delete_cookie("runscope_pair", samesite="Strict")
    return response


@app.post("/analyze")
def upload():
    browser = request.headers.get("X-RunScope-Browser") == "1"
    manual = hmac.compare_digest(request.headers.get("X-RunScope-Key","").encode(),key.encode())
    if not (manual or (browser and paired_browser())):
        return jsonify(error="Mac에 표시된 연결 코드를 확인하세요."),403
    if not busy.acquire(blocking=False):
        return jsonify(error="다른 영상 분석 중입니다."),409
    try:
        speed=float(request.form.get("speed","nan"))
        if not math.isfinite(speed) or not 0<speed<=40 or "video" not in request.files:
            raise ValueError("영상과 트레드밀 속도(km/h)를 확인하세요.")
        with tempfile.TemporaryDirectory(prefix="runscope-") as folder:
            temp=Path(folder)
            video=temp/"upload"
            request.files["video"].save(video)
            response = jsonify(analyze(video,speed,temp))
            if browser:
                response.set_cookie("runscope_pair",key,max_age=30*86400,httponly=True,samesite="Strict")
            return response
    except ValueError as e:
        return jsonify(error=str(e)),422
    except Exception:
        app.logger.exception("분석 실패")
        return jsonify(error="분석 실패. Mac 서버의 모델 파일과 실행 기록을 확인하세요."),500
    finally:
        busy.release()


if __name__=="__main__":
    print(f"연결 코드: {key}",flush=True)
    app.run(host="127.0.0.1",port=8765,threaded=True)
