import requests
from requests.auth import HTTPDigestAuth

ip = "10.141.53.51"
user = "admin"
pwd = "Tianji#HK2025"

url = f"http://{ip}/ISAPI/PTZCtrl/channels/1/continuous"
headers = {"Content-Type": "application/xml"}
data = '''<PTZData><zoom>-100</zoom></PTZData>'''

response = requests.put(url, data=data, headers=headers, auth=HTTPDigestAuth(user, pwd))
print(response.status_code, response.text)