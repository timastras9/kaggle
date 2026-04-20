# Quantum Kali MCP Server

🔗 **Repository**: https://github.com/timastras9/quantum-generative-gnn (Private)

## Overview

An **MCP (Model Context Protocol) server** that exposes Kali Linux's 600+ security tools through AI-powered function calling, enhanced with quantum neural network decision-making.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│           AI Assistant (Claude, etc.)               │
└─────────────────┬───────────────────────────────────┘
                  │ MCP Protocol
         ┌────────▼────────┐
         │   MCP Server    │
         │  (Function API) │
         └────────┬────────┘
                  │
    ┌─────────────┼─────────────┐
    │             │             │
┌───▼────┐  ┌────▼────┐  ┌────▼────┐
│Quantum │  │  Kali   │  │ Metaspl│
│  GNN   │  │  Tools  │  │  oit   │
│Decision│  │ Wrappers│  │   RPC  │
└────────┘  └─────────┘  └─────────┘
```

## Integrated Kali Tools

### Reconnaissance & Scanning
1. **nmap** - Network scanner and port discovery
2. **masscan** - Fast port scanner
3. **enum4linux** - SMB enumeration
4. **dnsenum** - DNS enumeration
5. **whatweb** - Web technology fingerprinting
6. **recon-ng** - Web reconnaissance framework
7. **theharvester** - Email/domain gathering

### Vulnerability Scanning
8. **nikto** - Web server vulnerability scanner
9. **OpenVAS** - Comprehensive vulnerability scanner
10. **wpscan** - WordPress vulnerability scanner
11. **sqlmap** - SQL injection scanner
12. **wapiti** - Web application vulnerability scanner
13. **skipfish** - Web application security scanner

### Exploitation
14. **metasploit** - Exploitation framework
15. **BeEF** - Browser exploitation framework
16. **exploit-db** - Exploit database
17. **searchsploit** - Offline exploit search

### Web Application Testing
18. **burp suite** - Web application security testing
19. **owasp-zap** - Web application security scanner
20. **commix** - Command injection exploiter
21. **sqlmap** - SQL injection automation

### Password Attacks
22. **john** - John the Ripper password cracker
23. **hashcat** - Advanced password recovery
24. **hydra** - Network logon cracker
25. **medusa** - Parallel password brute-forcer
26. **patator** - Multi-purpose brute-forcer
27. **cewl** - Custom wordlist generator

### Wireless Attacks
28. **aircrack-ng** - WiFi security auditing
29. **reaver** - WPS attack tool
30. **wifite** - Automated wireless attack tool
31. **kismet** - Wireless network detector
32. **bettercap** - Network attack framework

### Forensics & Analysis
33. **wireshark** - Network protocol analyzer
34. **tcpdump** - Packet analyzer
35. **volatility** - Memory forensics
36. **binwalk** - Firmware analysis
37. **foremost** - File recovery
38. **autopsy** - Digital forensics platform

### Social Engineering
39. **setoolkit** - Social Engineering Toolkit
40. **gophish** - Phishing framework

### Reporting Tools
41. **dradis** - Collaboration and reporting
42. **faraday** - Integrated penetration testing environment

## MCP Function Definitions

### Network Reconnaissance
```json
{
  "name": "scan_network",
  "description": "Scan a network range for live hosts and open ports using nmap",
  "parameters": {
    "target": "string - IP address or CIDR range",
    "scan_type": "enum - [quick, full, stealth, aggressive]",
    "ports": "string - Port range (e.g., '1-1000' or 'all')"
  },
  "authorization_level": "Level 2 - Active Defense"
}
```

### Vulnerability Assessment
```json
{
  "name": "scan_vulnerabilities",
  "description": "Scan target for known vulnerabilities",
  "parameters": {
    "target": "string - Target IP or hostname",
    "tool": "enum - [nikto, openvas, wpscan]",
    "depth": "enum - [quick, thorough]"
  },
  "authorization_level": "Level 2 - Active Defense"
}
```

### Exploit Search
```json
{
  "name": "search_exploits",
  "description": "Search for exploits matching vulnerability or platform",
  "parameters": {
    "query": "string - CVE ID, platform, or keyword",
    "source": "enum - [metasploit, exploit-db, both]"
  },
  "authorization_level": "Level 1 - Passive"
}
```

### Execute Exploit
```json
{
  "name": "execute_exploit",
  "description": "Execute a Metasploit exploit (requires Level 4 authorization)",
  "parameters": {
    "module": "string - Exploit module name",
    "target": "string - Target IP",
    "payload": "string - Payload to use",
    "options": "object - Module-specific options"
  },
  "authorization_level": "Level 4 - Offensive",
  "requires_human_approval": true
}
```

### Password Attack
```json
{
  "name": "brute_force_password",
  "description": "Attempt password brute force attack",
  "parameters": {
    "target": "string - Target service",
    "username": "string - Username to test",
    "wordlist": "string - Path to wordlist",
    "tool": "enum - [hydra, medusa, john]"
  },
  "authorization_level": "Level 3 - Limited Offensive",
  "requires_human_approval": true
}
```

### Web Application Testing
```json
{
  "name": "test_web_app",
  "description": "Test web application for vulnerabilities",
  "parameters": {
    "url": "string - Target URL",
    "tests": "array - [sqli, xss, lfi, rce, etc.]",
    "tool": "enum - [sqlmap, burp, zap]"
  },
  "authorization_level": "Level 2 - Active Defense"
}
```

### Wireless Attack
```json
{
  "name": "attack_wireless",
  "description": "Attack wireless network (WPA/WEP)",
  "parameters": {
    "interface": "string - Wireless interface",
    "bssid": "string - Target BSSID",
    "attack_type": "enum - [wpa, wep, wps]"
  },
  "authorization_level": "Level 3 - Limited Offensive"
}
```

### Packet Capture
```json
{
  "name": "capture_packets",
  "description": "Capture and analyze network traffic",
  "parameters": {
    "interface": "string - Network interface",
    "filter": "string - BPF filter",
    "duration": "number - Capture duration in seconds"
  },
  "authorization_level": "Level 2 - Active Defense"
}
```

### Social Engineering
```json
{
  "name": "phishing_campaign",
  "description": "Create and send phishing emails (authorized testing only)",
  "parameters": {
    "targets": "array - Email addresses",
    "template": "string - Email template",
    "landing_page": "string - Phishing page URL"
  },
  "authorization_level": "Level 3 - Limited Offensive",
  "requires_human_approval": true
}
```

### Quantum AI Recommendation
```json
{
  "name": "recommend_attack_path",
  "description": "Use quantum GNN to recommend optimal attack path",
  "parameters": {
    "threat_graph": "object - Current threat graph",
    "objective": "string - Attack objective",
    "constraints": "object - Legal and technical constraints"
  },
  "authorization_level": "Level 2 - Active Defense"
}
```

## Quantum GNN Integration

The MCP server uses the Quantum GNN to:

1. **Tool Selection**: Analyze threat graph and recommend best tools for each phase
2. **Attack Path Planning**: Find optimal sequences of tools to achieve objectives
3. **Risk Assessment**: Evaluate legal risk and success probability
4. **Adaptive Learning**: Learn from execution results to improve future recommendations

## Security & Legal Framework

### Authorization Levels
- **Level 1 (Passive)**: Read-only operations, search, analysis
- **Level 2 (Active Defense)**: Scanning, enumeration on own network
- **Level 3 (Limited Offensive)**: Active attacks with human approval
- **Level 4 (Offensive)**: Full exploitation, requires legal authorization

### Safety Features
- **Human-in-the-loop**: Critical operations require approval
- **Audit logging**: All actions logged with timestamps
- **Target validation**: Verify targets are authorized before offensive actions
- **Rate limiting**: Prevent accidental DoS
- **Sandboxing**: Isolate tool execution

## Example Usage

### Via Claude or AI Assistant

```
User: "I've detected a potential breach from 192.168.1.50. Help me investigate."

AI: Let me use the quantum security tools to investigate.

[Calls: scan_network with target="192.168.1.50"]
Result: Host is up, ports 22, 445, 3389 open

AI: I found open ports. Let me check for vulnerabilities.

[Calls: scan_vulnerabilities with target="192.168.1.50", tool="nikto"]
Result: Outdated SSH version detected, CVE-2023-XXXX

AI: Found CVE-2023-XXXX. Let me search for exploits.

[Calls: search_exploits with query="CVE-2023-XXXX"]
Result: 3 Metasploit modules found

AI: Based on the quantum threat graph analysis, I recommend:
1. Block IP at firewall (Level 1 - Auto-authorized)
2. Deploy honeypot on port 22 (Level 2 - Auto-authorized)
3. [If you approve] Execute counter-reconnaissance (Level 3 - Needs approval)

Would you like me to proceed with the recommended actions?
```

## Implementation Status

- [x] Metasploit RPC client
- [x] Threat graph integration
- [ ] MCP server implementation
- [ ] Kali tool wrappers (nmap, nikto, hydra, etc.)
- [ ] Quantum GNN decision engine
- [ ] Function calling interface
- [ ] Claude integration testing
- [ ] Security hardening
- [ ] Documentation

## Deployment

```bash
# Start MCP server
./bin/kali-mcp-server --port 8080 --auth-level 2

# Connect from Claude or other AI
# The server exposes MCP-compatible endpoints for function calling
```

## License Compliance

- **Metasploit**: BSD 3-Clause (Rapid7, Inc.)
- **Kali Tools**: Various (GPL, MIT, BSD) - see individual tool licenses
- **This Integration**: Respects all upstream licenses
- **Usage**: Must comply with local laws and obtain proper authorization

## Ethical Use

This system is designed for:
- ✅ Authorized penetration testing
- ✅ Defensive security operations
- ✅ Incident response
- ✅ Security research and education
- ✅ CTF competitions
- ❌ Unauthorized access to systems
- ❌ Malicious hacking
- ❌ Illegal activities

**By using this system, you agree to only use it on systems you own or have explicit written authorization to test.**
