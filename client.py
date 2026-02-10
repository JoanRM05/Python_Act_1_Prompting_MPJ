import requests

response = requests.post(
    "http://127.0.0.1:5000/chat",
    json={"message": "x = 10; if x = 10: print('Es diez')"}
)

print(response.json()["response"])