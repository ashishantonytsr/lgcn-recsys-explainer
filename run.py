import platform
import subprocess

system = platform.system()
# print(system)

if system == "Windows":
    subprocess.run(["cmd", "/c", "run.bat"], check=True)
else:
    subprocess.run(["bash", "run.sh"], check=True)