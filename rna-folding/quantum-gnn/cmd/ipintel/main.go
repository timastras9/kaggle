// cmd/ipintel/main.go
// Comprehensive IP Intelligence Tool - Port scan, Geolocation, DNS, Risk Assessment
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

type GeoLocation struct {
	Status      string  `json:"status"`
	Country     string  `json:"country"`
	CountryCode string  `json:"countryCode"`
	Region      string  `json:"region"`
	RegionName  string  `json:"regionName"`
	City        string  `json:"city"`
	Zip         string  `json:"zip"`
	Lat         float64 `json:"lat"`
	Lon         float64 `json:"lon"`
	Timezone    string  `json:"timezone"`
	ISP         string  `json:"isp"`
	Org         string  `json:"org"`
	AS          string  `json:"as"`
}

type PortResult struct {
	Port    int    `json:"port"`
	State   string `json:"state"`
	Service string `json:"service"`
	Banner  string `json:"banner,omitempty"`
}

type IntelReport struct {
	Target      string       `json:"target"`
	ResolvedIP  string       `json:"resolved_ip"`
	ScanTime    string       `json:"scan_time"`
	Duration    string       `json:"duration"`
	Geo         *GeoLocation `json:"geolocation,omitempty"`
	ReverseDNS  []string     `json:"reverse_dns,omitempty"`
	OpenPorts   []PortResult `json:"open_ports"`
	RiskScore   int          `json:"risk_score"`
	RiskFactors []string     `json:"risk_factors"`
}

var commonPorts = map[int]string{
	21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS",
	80: "HTTP", 110: "POP3", 111: "RPCBind", 135: "MSRPC", 139: "NetBIOS",
	143: "IMAP", 443: "HTTPS", 445: "SMB", 993: "IMAPS", 995: "POP3S",
	1433: "MSSQL", 1521: "Oracle", 3306: "MySQL", 3389: "RDP", 5432: "PostgreSQL",
	5900: "VNC", 6379: "Redis", 8000: "HTTP-Alt", 8080: "HTTP-Proxy", 8443: "HTTPS-Alt",
	9200: "Elasticsearch", 11211: "Memcached", 27017: "MongoDB",
}

var highRiskPorts = map[int]string{
	21: "FTP - Cleartext", 23: "Telnet - Insecure", 135: "MSRPC - Windows vulns",
	139: "NetBIOS - SMB vulns", 445: "SMB - EternalBlue risk", 1433: "MSSQL - DB access",
	3306: "MySQL - DB access", 3389: "RDP - Remote access", 5432: "PostgreSQL - DB access",
	5900: "VNC - Remote desktop", 6379: "Redis - Often unprotected", 11211: "Memcached - DDoS amp",
	27017: "MongoDB - Often unprotected",
}

func getGeoLocation(ip string) *GeoLocation {
	client := &http.Client{Timeout: 10 * time.Second}
	resp, err := client.Get(fmt.Sprintf("http://ip-api.com/json/%s", ip))
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	var geo GeoLocation
	json.Unmarshal(body, &geo)
	if geo.Status == "success" {
		return &geo
	}
	return nil
}

func getReverseDNS(ip string) []string {
	names, err := net.LookupAddr(ip)
	if err != nil {
		return []string{}
	}
	return names
}

func grabBanner(target string, port int) string {
	conn, err := net.DialTimeout("tcp", fmt.Sprintf("%s:%d", target, port), time.Second*2)
	if err != nil {
		return ""
	}
	defer conn.Close()
	conn.SetReadDeadline(time.Now().Add(2 * time.Second))
	buf := make([]byte, 512)
	n, _ := conn.Read(buf)
	if n == 0 && (port == 80 || port == 8080 || port == 8000) {
		conn.Write([]byte("HEAD / HTTP/1.0\r\n\r\n"))
		n, _ = conn.Read(buf)
	}
	if n > 0 {
		s := strings.Map(func(r rune) rune {
			if r >= 32 && r < 127 {
				return r
			}
			return -1
		}, string(buf[:n]))
		if len(s) > 80 {
			s = s[:80] + "..."
		}
		return strings.TrimSpace(s)
	}
	return ""
}

func scanPorts(target string, ports []int, workers int, timeout time.Duration, banners bool) []PortResult {
	var results []PortResult
	var mu sync.Mutex
	var wg sync.WaitGroup
	ch := make(chan int, workers)

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for port := range ch {
				conn, err := net.DialTimeout("tcp", fmt.Sprintf("%s:%d", target, port), timeout)
				if err == nil {
					conn.Close()
					svc := "unknown"
					if s, ok := commonPorts[port]; ok {
						svc = s
					}
					banner := ""
					if banners {
						banner = grabBanner(target, port)
					}
					mu.Lock()
					results = append(results, PortResult{port, "open", svc, banner})
					mu.Unlock()
				}
			}
		}()
	}
	for _, p := range ports {
		ch <- p
	}
	close(ch)
	wg.Wait()
	sort.Slice(results, func(i, j int) bool { return results[i].Port < results[j].Port })
	return results
}

func calcRisk(ports []PortResult) (int, []string) {
	score := 0
	factors := []string{}
	for _, p := range ports {
		if risk, ok := highRiskPorts[p.Port]; ok {
			score += 15
			factors = append(factors, fmt.Sprintf("Port %d: %s", p.Port, risk))
		}
	}
	if len(ports) > 15 {
		score += 20
		factors = append(factors, "Many open ports - weak firewall")
	}
	if score > 100 {
		score = 100
	}
	return score, factors
}

func main() {
	target := flag.String("target", "", "Target IP or hostname")
	quick := flag.Bool("quick", false, "Quick scan (top 100 ports)")
	full := flag.Bool("full", false, "Full scan (all 65535 ports)")
	workers := flag.Int("workers", 1000, "Concurrent workers")
	timeout := flag.Int("timeout", 500, "Timeout in ms")
	noBanners := flag.Bool("no-banners", false, "Skip banner grabbing")
	noGeo := flag.Bool("no-geo", false, "Skip geolocation")
	jsonOut := flag.Bool("json", false, "JSON output")
	flag.Parse()

	if *target == "" {
		fmt.Println("Usage: ipintel -target <ip/hostname> [options]")
		flag.PrintDefaults()
		return
	}

	start := time.Now()
	report := IntelReport{Target: *target, ScanTime: start.Format(time.RFC3339)}

	// Resolve hostname
	ip := net.ParseIP(*target)
	if ip == nil {
		ips, err := net.LookupIP(*target)
		if err == nil && len(ips) > 0 {
			report.ResolvedIP = ips[0].String()
		} else {
			report.ResolvedIP = *target
		}
	} else {
		report.ResolvedIP = *target
	}

	if !*jsonOut {
		fmt.Println("\n╔═══════════════════════════════════════════════════════════════╗")
		fmt.Println("║            IP INTELLIGENCE REPORT                             ║")
		fmt.Println("╚═══════════════════════════════════════════════════════════════╝")
		fmt.Printf("Target: %s (%s)\n\n", *target, report.ResolvedIP)
	}

	var wg sync.WaitGroup

	// Geolocation
	if !*noGeo {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if !*jsonOut {
				fmt.Println("[*] Fetching geolocation...")
			}
			report.Geo = getGeoLocation(report.ResolvedIP)
		}()
	}

	// Reverse DNS
	wg.Add(1)
	go func() {
		defer wg.Done()
		if !*jsonOut {
			fmt.Println("[*] Performing reverse DNS lookup...")
		}
		report.ReverseDNS = getReverseDNS(report.ResolvedIP)
	}()

	// Port scan
	var ports []int
	if *full {
		if !*jsonOut {
			fmt.Println("[*] Full port scan (1-65535)...")
		}
		for i := 1; i <= 65535; i++ {
			ports = append(ports, i)
		}
	} else if *quick {
		if !*jsonOut {
			fmt.Println("[*] Quick scan (top 100 ports)...")
		}
		ports = []int{21, 22, 23, 25, 53, 80, 110, 111, 135, 139, 143, 443, 445,
			993, 995, 1433, 1521, 3306, 3389, 5432, 5900, 6379, 8000, 8080, 8443,
			9200, 11211, 27017, 465, 587, 993, 995, 1080, 1194, 2049, 2082, 2222,
			3128, 3690, 4443, 5000, 5672, 5984, 6443, 7001, 8008, 8081, 8888, 9000,
			9042, 9090, 9092, 9300, 9418, 10000, 15672, 27018, 50000}
	} else {
		if !*jsonOut {
			fmt.Println("[*] Standard scan (ports 1-1024)...")
		}
		for i := 1; i <= 1024; i++ {
			ports = append(ports, i)
		}
	}

	report.OpenPorts = scanPorts(report.ResolvedIP, ports, *workers, time.Duration(*timeout)*time.Millisecond, !*noBanners)
	wg.Wait()

	report.RiskScore, report.RiskFactors = calcRisk(report.OpenPorts)
	report.Duration = time.Since(start).String()

	if *jsonOut {
		data, _ := json.MarshalIndent(report, "", "  ")
		fmt.Println(string(data))
		return
	}

	// Print results
	if report.Geo != nil {
		fmt.Println("\n┌─────────────────────────────────────────────────────────────┐")
		fmt.Println("│ GEOLOCATION                                                 │")
		fmt.Println("├─────────────────────────────────────────────────────────────┤")
		fmt.Printf("│ Country:  %-50s │\n", fmt.Sprintf("%s (%s)", report.Geo.Country, report.Geo.CountryCode))
		fmt.Printf("│ Region:   %-50s │\n", report.Geo.RegionName)
		fmt.Printf("│ City:     %-50s │\n", report.Geo.City)
		fmt.Printf("│ Coords:   %-50s │\n", fmt.Sprintf("%.4f, %.4f", report.Geo.Lat, report.Geo.Lon))
		fmt.Printf("│ Timezone: %-50s │\n", report.Geo.Timezone)
		fmt.Printf("│ ISP:      %-50s │\n", truncate(report.Geo.ISP, 50))
		fmt.Printf("│ Org:      %-50s │\n", truncate(report.Geo.Org, 50))
		fmt.Printf("│ ASN:      %-50s │\n", truncate(report.Geo.AS, 50))
		fmt.Println("└─────────────────────────────────────────────────────────────┘")
	}

	if len(report.ReverseDNS) > 0 {
		fmt.Println("\n┌─────────────────────────────────────────────────────────────┐")
		fmt.Println("│ REVERSE DNS                                                 │")
		fmt.Println("├─────────────────────────────────────────────────────────────┤")
		for _, name := range report.ReverseDNS {
			fmt.Printf("│ %-59s │\n", truncate(name, 59))
		}
		fmt.Println("└─────────────────────────────────────────────────────────────┘")
	}

	fmt.Println("\n┌─────────────────────────────────────────────────────────────┐")
	fmt.Println("│ OPEN PORTS                                                  │")
	fmt.Println("├─────────────────────────────────────────────────────────────┤")
	if len(report.OpenPorts) == 0 {
		fmt.Println("│ No open ports found                                         │")
	} else {
		fmt.Println("│ PORT       STATE    SERVICE         BANNER                  │")
		for _, p := range report.OpenPorts {
			fmt.Printf("│ %-10s %-8s %-15s %-24s │\n",
				fmt.Sprintf("%d/tcp", p.Port), p.State, truncate(p.Service, 15), truncate(p.Banner, 24))
		}
	}
	fmt.Println("└─────────────────────────────────────────────────────────────┘")

	// Risk
	risk := "LOW"
	icon := "🟢"
	if report.RiskScore >= 30 {
		risk, icon = "MEDIUM", "🟡"
	}
	if report.RiskScore >= 60 {
		risk, icon = "HIGH", "🟠"
	}
	if report.RiskScore >= 80 {
		risk, icon = "CRITICAL", "🔴"
	}

	fmt.Println("\n┌─────────────────────────────────────────────────────────────┐")
	fmt.Println("│ RISK ASSESSMENT                                             │")
	fmt.Println("├─────────────────────────────────────────────────────────────┤")
	fmt.Printf("│ Score: %d/100 %s %-45s │\n", report.RiskScore, icon, risk)
	if len(report.RiskFactors) > 0 {
		fmt.Println("├─────────────────────────────────────────────────────────────┤")
		for _, f := range report.RiskFactors {
			fmt.Printf("│  • %-56s │\n", truncate(f, 56))
		}
	}
	fmt.Println("└─────────────────────────────────────────────────────────────┘")

	fmt.Printf("\nScan completed in %s\n", report.Duration)
}

func truncate(s string, max int) string {
	if len(s) <= max {
		return s
	}
	return s[:max-3] + "..."
}
