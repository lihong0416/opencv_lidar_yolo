import paramiko

USERNAME = "dnt"
PASSWORD = "Tianji#HK2025"

# 根据你描述的“10.142.52.1 到 55.1”以及 652–655 的编号，假定如下映射
hosts = {
    "RTGC-TT652-IPC": "10.142.52.1",
    "RTGC-TT653-IPC": "10.142.53.1",
    "RTGC-TT654-IPC": "10.142.54.1",
    "RTGC-TT655-IPC": "10.142.55.1",
}

# 只取 df -h 输出中 /dev/sda2 这一行的第五列（Use%）
REMOTE_CMD = r"""df -h | awk '$1=="/dev/sda2" {print $5}'"""

def check_host(name: str, ip: str) -> str:
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        ssh.connect(ip, username=USERNAME, password=PASSWORD, timeout=10)
        stdin, stdout, stderr = ssh.exec_command(REMOTE_CMD, timeout=10)

        out = stdout.read().decode().strip()
        err = stderr.read().decode().strip()

        if out:
            return f"{name} ({ip}) /dev/sda2 Use%: {out}"
        elif err:
            return f"{name} ({ip}) 获取失败，错误信息: {err}"
        else:
            return f"{name} ({ip}) 未找到 /dev/sda2 的 df 信息"
    except Exception as e:
        return f"{name} ({ip}) 连接/执行失败: {e}"
    finally:
        ssh.close()

def main():
    for name, ip in hosts.items():
        result = check_host(name, ip)
        print(result)

if __name__ == "__main__":
    main()