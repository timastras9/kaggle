#!/usr/bin/env python3
"""
Build a comprehensive command dataset from Linux, macOS, and CMD commands
"""
import csv
import json
import os

def load_csv_commands(filepath, platform="Linux"):
    """Load commands from CSV file"""
    commands = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get('name', '').strip()
            desc = row.get('description', '').strip()
            if name and desc:
                commands.append((name, desc, platform))
    return commands

def generate_dialog_pairs(commands):
    """Generate multiple question variations for each command"""
    dialogs = []

    question_templates = [
        "what is {}?",
        "what does {} do?",
        "explain the {} command",
        "how do I use {}?",
        "what is the {} command?",
        "tell me about {}",
        "describe {}",
    ]

    answer_templates = [
        "The {} command: {}",
        "Use {} to {}",
        "{} - {}",
        "The {} command is used to {}",
        "{}: {}",
    ]

    # Natural language to command execution mappings
    nl_to_cmd_mappings = {
        "ls": [
            ("list files", "ls"),
            ("show me my files", "ls -la"),
            ("what files are here", "ls"),
            ("show directory contents", "ls -l"),
            ("list all files including hidden", "ls -la"),
        ],
        "cd": [
            ("go to home directory", "cd ~"),
            ("change to parent directory", "cd .."),
            ("navigate to downloads", "cd ~/Downloads"),
        ],
        "pwd": [
            ("where am I", "pwd"),
            ("show current directory", "pwd"),
            ("print working directory", "pwd"),
        ],
        "grep": [
            ("search for text in file", "grep 'pattern' filename"),
            ("find lines containing error", "grep 'error' logfile.log"),
        ],
        "cat": [
            ("show file contents", "cat filename"),
            ("display file", "cat filename"),
            ("read file", "cat filename"),
        ],
        "mkdir": [
            ("create new folder", "mkdir foldername"),
            ("make directory", "mkdir dirname"),
            ("create a folder called test", "mkdir test"),
        ],
        "rm": [
            ("delete file", "rm filename"),
            ("remove file", "rm filename"),
            ("delete folder", "rm -rf foldername"),
        ],
        "cp": [
            ("copy file", "cp source destination"),
            ("duplicate file", "cp file1 file2"),
        ],
        "mv": [
            ("move file", "mv source destination"),
            ("rename file", "mv oldname newname"),
        ],
        "chmod": [
            ("make file executable", "chmod +x filename"),
            ("change file permissions", "chmod 755 filename"),
        ],
        "ps": [
            ("show running processes", "ps aux"),
            ("list processes", "ps -ef"),
            ("what processes are running", "ps aux"),
        ],
        "kill": [
            ("stop process", "kill PID"),
            ("terminate process", "kill -9 PID"),
        ],
        "top": [
            ("show system resources", "top"),
            ("monitor cpu usage", "top"),
        ],
        "df": [
            ("show disk space", "df -h"),
            ("check disk usage", "df -h"),
            ("how much disk space", "df -h"),
        ],
        "du": [
            ("show folder size", "du -sh foldername"),
            ("check directory size", "du -sh ."),
        ],
        "tar": [
            ("compress folder", "tar -czf archive.tar.gz folder"),
            ("extract archive", "tar -xzf archive.tar.gz"),
            ("create tarball", "tar -cf archive.tar folder"),
        ],
        "ssh": [
            ("connect to remote server", "ssh user@hostname"),
            ("remote login", "ssh user@server"),
        ],
        "scp": [
            ("copy file to server", "scp file user@server:/path"),
            ("download file from server", "scp user@server:/file ."),
        ],
        "wget": [
            ("download file from url", "wget URL"),
            ("fetch file from internet", "wget URL"),
        ],
        "curl": [
            ("fetch url", "curl URL"),
            ("make http request", "curl -X GET URL"),
        ],
        "ping": [
            ("check network connection", "ping hostname"),
            ("test connectivity", "ping -c 4 hostname"),
        ],
        "ifconfig": [
            ("show network interfaces", "ifconfig"),
            ("check ip address", "ifconfig"),
        ],
        "netstat": [
            ("show network connections", "netstat -an"),
            ("list open ports", "netstat -tuln"),
        ],
        "find": [
            ("find file by name", "find . -name 'filename'"),
            ("search for file", "find /path -name '*.txt'"),
        ],
        "awk": [
            ("process text columns", "awk '{print $1}' file"),
            ("extract fields", "awk -F: '{print $1}' file"),
        ],
        "sed": [
            ("replace text in file", "sed 's/old/new/g' file"),
            ("stream edit", "sed -i 's/search/replace/g' file"),
        ],
        "head": [
            ("show first lines", "head -n 10 file"),
            ("view beginning of file", "head file"),
        ],
        "tail": [
            ("show last lines", "tail -n 20 file"),
            ("view end of file", "tail file"),
            ("follow log file", "tail -f logfile"),
        ],
        "sort": [
            ("sort file contents", "sort file"),
            ("sort numerically", "sort -n file"),
        ],
        "uniq": [
            ("remove duplicate lines", "uniq file"),
            ("show unique lines", "sort file | uniq"),
        ],
        "wc": [
            ("count lines in file", "wc -l file"),
            ("count words", "wc -w file"),
        ],
        "date": [
            ("show current date", "date"),
            ("what time is it", "date"),
            ("current timestamp", "date +%s"),
        ],
        "whoami": [
            ("who am I", "whoami"),
            ("current user", "whoami"),
        ],
        "uname": [
            ("show system info", "uname -a"),
            ("what operating system", "uname -s"),
        ],
        "uptime": [
            ("how long system running", "uptime"),
            ("system uptime", "uptime"),
        ],
        "free": [
            ("show memory usage", "free -h"),
            ("check ram", "free -m"),
        ],
        "history": [
            ("show command history", "history"),
            ("recent commands", "history | tail -20"),
        ],
        "clear": [
            ("clear screen", "clear"),
            ("clear terminal", "clear"),
        ],
        "echo": [
            ("print text", "echo 'message'"),
            ("display message", "echo 'Hello World'"),
        ],
        "env": [
            ("show environment variables", "env"),
            ("list env vars", "env | grep PATH"),
        ],
        "export": [
            ("set environment variable", "export VAR=value"),
            ("add to path", "export PATH=$PATH:/newpath"),
        ],
    }

    for name, desc, platform in commands:
        # Clean up description
        desc = desc.strip()
        if desc.endswith('•'):
            desc = desc[:-1].strip()

        # Generate variations
        for i, q_template in enumerate(question_templates):
            question = q_template.format(name)
            answer = answer_templates[i % len(answer_templates)].format(name, desc)

            dialogs.append({
                "user": question,
                "assistant": answer
            })

        # Add platform-specific questions
        if platform == "Linux":
            dialogs.append({
                "user": f"what is the Linux command {name}?",
                "assistant": f"The Linux command {name}: {desc}"
            })
        elif platform == "macOS":
            dialogs.append({
                "user": f"what is the macOS command {name}?",
                "assistant": f"The macOS command {name}: {desc}"
            })
        elif platform == "Windows":
            dialogs.append({
                "user": f"what is the Windows command {name}?",
                "assistant": f"The Windows CMD command {name}: {desc}"
            })

        # Add NLP to command execution pairs
        if name.lower() in nl_to_cmd_mappings:
            for nl_phrase, cmd in nl_to_cmd_mappings[name.lower()]:
                dialogs.append({
                    "user": nl_phrase,
                    "assistant": f"EXECUTE: {cmd}"
                })

    # Add generic execution patterns
    generic_exec_patterns = [
        ("run ls command", "EXECUTE: ls"),
        ("execute pwd", "EXECUTE: pwd"),
        ("run the date command", "EXECUTE: date"),
        ("show me processes", "EXECUTE: ps aux"),
        ("list running processes", "EXECUTE: ps aux"),
        ("check system uptime", "EXECUTE: uptime"),
        ("show disk usage", "EXECUTE: df -h"),
        ("display memory info", "EXECUTE: free -h"),
        ("show current directory", "EXECUTE: pwd"),
        ("list all files", "EXECUTE: ls -la"),
        ("find my ip address", "EXECUTE: ifconfig | grep inet"),
        ("check network status", "EXECUTE: netstat -an"),
        ("show system information", "EXECUTE: uname -a"),
        ("who is logged in", "EXECUTE: who"),
        ("show environment", "EXECUTE: env"),
        ("clear the screen", "EXECUTE: clear"),
        ("show command history", "EXECUTE: history"),
        ("what is my username", "EXECUTE: whoami"),
        # Direct command patterns (when user types actual commands)
        ("openssl version", "EXECUTE: openssl version"),
        ("nmap --version", "EXECUTE: nmap --version"),
        ("python --version", "EXECUTE: python --version"),
        ("python3 --version", "EXECUTE: python3 --version"),
        ("go version", "EXECUTE: go version"),
        ("node --version", "EXECUTE: node --version"),
        ("npm --version", "EXECUTE: npm --version"),
        ("git --version", "EXECUTE: git --version"),
        ("curl --version", "EXECUTE: curl --version"),
        ("which nmap", "EXECUTE: which nmap"),
        ("which openssl", "EXECUTE: which openssl"),
        ("which python", "EXECUTE: which python"),
        ("type nmap", "EXECUTE: type nmap"),
        ("uname -a", "EXECUTE: uname -a"),
        ("id", "EXECUTE: id"),
        ("hostname", "EXECUTE: hostname"),
        ("ifconfig", "EXECUTE: ifconfig"),
        ("ip addr", "EXECUTE: ip addr"),
        ("netstat -tuln", "EXECUTE: netstat -tuln"),
        ("ss -tuln", "EXECUTE: ss -tuln"),
        ("cat /etc/passwd", "EXECUTE: cat /etc/passwd"),
        ("cat /etc/hosts", "EXECUTE: cat /etc/hosts"),
    ]

    for nl_phrase, response in generic_exec_patterns:
        dialogs.append({
            "user": nl_phrase,
            "assistant": response
        })

    # Kali Linux / Pentesting NLP mappings (require confirmation)
    pentest_exec_patterns = [
        # Network scanning
        ("scan network", "CONFIRM: nmap -sn 192.168.1.0/24"),
        ("port scan target", "CONFIRM: nmap -sV TARGET"),
        ("quick port scan", "CONFIRM: nmap -F TARGET"),
        ("full port scan", "CONFIRM: nmap -p- TARGET"),
        ("scan for vulnerabilities", "CONFIRM: nmap --script vuln TARGET"),
        ("discover hosts on network", "CONFIRM: netdiscover -r 192.168.1.0/24"),
        ("scan all ports fast", "CONFIRM: masscan -p1-65535 TARGET --rate=1000"),

        # Web scanning
        ("scan website", "CONFIRM: nikto -h TARGET"),
        ("find hidden directories", "CONFIRM: gobuster dir -u TARGET -w /usr/share/wordlists/dirb/common.txt"),
        ("brute force directories", "CONFIRM: dirb TARGET"),
        ("fuzz web application", "CONFIRM: ffuf -u TARGET/FUZZ -w /usr/share/seclists/Discovery/Web-Content/common.txt"),
        ("scan wordpress site", "CONFIRM: wpscan --url TARGET"),
        ("fingerprint website", "CONFIRM: whatweb TARGET"),
        ("detect waf", "CONFIRM: wafw00f TARGET"),

        # SQL injection
        ("test for sql injection", "CONFIRM: sqlmap -u TARGET --batch"),
        ("dump database", "CONFIRM: sqlmap -u TARGET --dump --batch"),
        ("find sql vulnerabilities", "CONFIRM: sqlmap -u TARGET --risk=3 --level=5 --batch"),

        # Password cracking
        ("crack password hash", "CONFIRM: john --wordlist=/usr/share/wordlists/rockyou.txt HASHFILE"),
        ("brute force login", "CONFIRM: hydra -l admin -P /usr/share/wordlists/rockyou.txt TARGET ssh"),
        ("crack wifi password", "CONFIRM: aircrack-ng -w /usr/share/wordlists/rockyou.txt CAPFILE"),
        ("hashcat attack", "CONFIRM: hashcat -m 0 -a 0 HASHFILE /usr/share/wordlists/rockyou.txt"),

        # Exploitation
        ("start metasploit", "CONFIRM: msfconsole"),
        ("search exploits", "CONFIRM: searchsploit TERM"),
        ("generate payload", "CONFIRM: msfvenom -p linux/x64/shell_reverse_tcp LHOST=IP LPORT=PORT -f elf -o shell"),
        ("start social engineering toolkit", "CONFIRM: setoolkit"),

        # Enumeration
        ("enumerate smb shares", "CONFIRM: smbmap -H TARGET"),
        ("enumerate windows system", "CONFIRM: enum4linux -a TARGET"),
        ("scan snmp", "CONFIRM: snmpwalk -v2c -c public TARGET"),
        ("enumerate subdomains", "CONFIRM: subfinder -d DOMAIN"),
        ("harvest emails", "CONFIRM: theHarvester -d DOMAIN -b all"),

        # Post-exploitation
        ("check privilege escalation linux", "CONFIRM: linpeas.sh"),
        ("check privilege escalation windows", "CONFIRM: winpeas.exe"),
        ("dump credentials", "CONFIRM: mimikatz"),
        ("create tunnel", "CONFIRM: chisel server -p 8080 --reverse"),

        # Network attacks
        ("start responder", "CONFIRM: responder -I eth0"),
        ("arp spoof", "CONFIRM: arpspoof -i eth0 -t TARGET GATEWAY"),
        ("man in the middle", "CONFIRM: ettercap -T -M arp:remote /TARGET// /GATEWAY//"),
        ("capture packets", "CONFIRM: tcpdump -i eth0 -w capture.pcap"),

        # Wireless
        ("monitor wifi", "CONFIRM: airmon-ng start wlan0"),
        ("capture wifi handshake", "CONFIRM: airodump-ng wlan0mon"),
        ("deauth attack", "CONFIRM: aireplay-ng -0 10 -a BSSID wlan0mon"),
        ("automated wifi attack", "CONFIRM: wifite"),

        # Forensics
        ("analyze memory dump", "CONFIRM: volatility -f DUMPFILE imageinfo"),
        ("extract files from binary", "CONFIRM: binwalk -e BINARY"),
        ("recover deleted files", "CONFIRM: foremost -i DISK -o OUTPUT"),

        # Reconnaissance
        ("osint gather info", "CONFIRM: recon-ng"),
        ("map attack surface", "CONFIRM: amass enum -d DOMAIN"),
        ("dns enumeration", "CONFIRM: dnsenum DOMAIN"),
        ("find vulnerabilities", "CONFIRM: nuclei -u TARGET"),
    ]

    for nl_phrase, response in pentest_exec_patterns:
        dialogs.append({
            "user": nl_phrase,
            "assistant": response
        })

    return dialogs

def main():
    all_commands = []

    # Load Linux commands
    linux_path = "data/linux_commands.csv"
    if os.path.exists(linux_path):
        linux_cmds = load_csv_commands(linux_path, "Linux")
        all_commands.extend(linux_cmds)
        print(f"Loaded {len(linux_cmds)} Linux commands")

    # Load macOS commands
    macos_path = "data/macos_commands.csv"
    if os.path.exists(macos_path):
        macos_cmds = load_csv_commands(macos_path, "macOS")
        all_commands.extend(macos_cmds)
        print(f"Loaded {len(macos_cmds)} macOS commands")

    # Load Windows CMD commands
    cmd_path = "data/cmd_commands.csv"
    if os.path.exists(cmd_path):
        cmd_cmds = load_csv_commands(cmd_path, "Windows")
        all_commands.extend(cmd_cmds)
        print(f"Loaded {len(cmd_cmds)} Windows CMD commands")

    # Load VBScript commands (bonus)
    vbs_path = "data/vbscript_commands.csv"
    if os.path.exists(vbs_path):
        vbs_cmds = load_csv_commands(vbs_path, "VBScript")
        all_commands.extend(vbs_cmds)
        print(f"Loaded {len(vbs_cmds)} VBScript commands")

    # Load Kali Linux pentesting tools
    kali_path = "data/kali_commands.csv"
    if os.path.exists(kali_path):
        kali_cmds = load_csv_commands(kali_path, "Kali")
        all_commands.extend(kali_cmds)
        print(f"Loaded {len(kali_cmds)} Kali Linux tools")

    print(f"\nTotal unique commands: {len(all_commands)}")

    # Generate dialog pairs
    dialogs = generate_dialog_pairs(all_commands)
    print(f"Generated {len(dialogs)} dialog pairs")

    # Save to JSON
    output_path = "data/comprehensive_cmd_dialogs.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dialogs, f, indent=2, ensure_ascii=False)

    print(f"\nSaved to {output_path}")

    # Show some examples
    print("\nExample dialogs:")
    for dialog in dialogs[:3]:
        print(f"  Q: {dialog['user']}")
        print(f"  A: {dialog['assistant']}")
        print()

if __name__ == "__main__":
    main()
