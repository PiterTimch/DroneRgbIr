"""Run the API and optional Cloudflare quick tunnel in Google Colab."""
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import uvicorn

from thermal_audit.api.app import app


def load_colab_secrets():
    try:
        from google.colab import userdata
    except ImportError:
        print("Colab Secrets недоступні (процес запущено поза Google Colab).")
        return
    for name in ("GROQ_API_KEY","GEMINI_API_KEY","OPENROUTER_API_KEY","DEEPSEEK_API_KEY"):
        try:
            value=userdata.get(name)
            if value:
                os.environ[name]=value.strip()
                print(f"Colab Secret {name}: завантажено")
            else:
                print(f"Colab Secret {name}: порожній або не заданий")
        except Exception as exc:
            print(f"Colab Secret {name}: не прочитано ({type(exc).__name__}); перевірте Secret та доступ ноутбука")


def main():
    load_colab_secrets()
    if sys.platform.startswith("linux") and not os.path.exists("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try: subprocess.run(["apt-get","-qq","update"],check=True); subprocess.run(["apt-get","-qq","install","-y","fonts-dejavu-core"],check=True)
        except (OSError,subprocess.CalledProcessError): pass
    threading.Thread(target=lambda:uvicorn.run(app,host="0.0.0.0",port=8000,log_level="warning"),daemon=True).start()
    time.sleep(2); print("API: http://localhost:8000/docs")
    cloudflared=shutil.which("cloudflared")
    if not cloudflared and sys.platform.startswith("linux"):
        cloudflared="/usr/local/bin/cloudflared"
        try:
            urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",cloudflared)
            os.chmod(cloudflared,0o755)
        except Exception:
            cloudflared=None
    if cloudflared:
        proc=subprocess.Popen([cloudflared,"tunnel","--url","http://localhost:8000"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:
            if "trycloudflare.com" in line: print(line.strip())
    else: print("cloudflared не знайдено; встановіть його для публічного тунелю.")


if __name__=="__main__": main()
