import requests

url = "http://127.0.0.1:5001/predict"
file_path = r"C:\Users\ujjwa\OneDrive\Desktop\alan.mp3"

with open(file_path, "rb") as f:
    response = requests.post(url, files={"file": f})

print("Status code:", response.status_code)
print("Response:", response.text)