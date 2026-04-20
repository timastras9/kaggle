// cmd/netscan/main.go
// Network Scanner - Discover live hosts on a subnet using TCP ping and port probes
package main

import (
	"flag"
	"fmt"
	"net"
	"sort"
	"strings"
	"sync"
	"time"
)

type Host struct {
	IP       string   `json:"ip"`
	Hostname string   `json:"hostname"`
	Alive    bool     `json:"alive"`
	OpenPort int      `json:"open_port"`
	Method   string   `json:"method"`
}

func parseSubnet(target string) ([]string, error) {
	var ips []string

	// Check if it's CIDR notation (e.g., 192.168.1.0/24)
	if strings.Contains(target, "/") {
		_, ipnet, err := net.ParseCIDR(target)
		if err != nil {
			return nil, err
		}

		// Iterate through all IPs in the subnet
		for ip := ipnet.IP.Mask(ipnet.Mask); ipnet.Contains(ip); incrementIP(ip) {
			ips = append(ips, ip.String())
		}

		// Remove network and broadcast addresses for /24 and larger
		if len(ips) > 2 {
			ips = ips[1 : len(ips)-1]
		}
	} else if strings.Contains(target, "-") {
		// Range notation (e.g., 192.168.1.1-254)
		parts := strings.Split(target, ".")
		if len(parts) != 4 {
			return nil, fmt.Errorf("invalid IP range format")
		}

		rangeParts := strings.Split(parts[3], "-")
		if len(rangeParts) != 2 {
			return nil, fmt.Errorf("invalid range format")
		}

		var start, end int
		fmt.Sscanf(rangeParts[0], "%d", &start)
		fmt.Sscanf(rangeParts[1], "%d", &end)

		prefix := strings.Join(parts[:3], ".")
		for i := start; i <= end; i++ {
			ips = append(ips, fmt.Sprintf("%s.%d", prefix, i))
		}
	} else {
		// Single IP - infer /24 subnet
		parts := strings.Split(target, ".")
		if len(parts) == 4 {
			prefix := strings.Join(parts[:3], ".")
			for i := 1; i <= 254; i++ {
				ips = append(ips, fmt.Sprintf("%s.%d", prefix, i))
			}
		} else {
			return nil, fmt.Errorf("invalid target format")
		}
	}

	return ips, nil
}

func incrementIP(ip net.IP) {
	for j := len(ip) - 1; j >= 0; j-- {
		ip[j]++
		if ip[j] > 0 {
			break
		}
	}
}

func pingHost(ip string, timeout time.Duration, ports []int) *Host {
	host := &Host{IP: ip, Alive: false}

	// Try common ports to detect if host is alive
	for _, port := range ports {
		address := fmt.Sprintf("%s:%d", ip, port)
		conn, err := net.DialTimeout("tcp", address, timeout)
		if err == nil {
			conn.Close()
			host.Alive = true
			host.OpenPort = port
			host.Method = "TCP"

			// Try to get hostname
			names, err := net.LookupAddr(ip)
			if err == nil && len(names) > 0 {
				host.Hostname = strings.TrimSuffix(names[0], ".")
			}
			return host
		}
	}

	return host
}

func scanSubnet(ips []string, workers int, timeout time.Duration, ports []int) []Host {
	var liveHosts []Host
	var mu sync.Mutex
	var wg sync.WaitGroup

	ipChan := make(chan string, workers)

	// Start workers
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for ip := range ipChan {
				host := pingHost(ip, timeout, ports)
				if host.Alive {
					mu.Lock()
					liveHosts = append(liveHosts, *host)
					mu.Unlock()
				}
			}
		}()
	}

	// Send IPs to scan
	for _, ip := range ips {
		ipChan <- ip
	}
	close(ipChan)

	wg.Wait()

	// Sort by IP
	sort.Slice(liveHosts, func(i, j int) bool {
		return liveHosts[i].IP < liveHosts[j].IP
	})

	return liveHosts
}

func main() {
	target := flag.String("target", "", "Target subnet (CIDR, range, or single IP for /24)")
	workers := flag.Int("workers", 256, "Concurrent workers")
	timeout := flag.Int("timeout", 300, "Connection timeout in ms")
	flag.Parse()

	if *target == "" {
		fmt.Println("Usage: netscan -target <subnet> [options]")
		fmt.Println("\nFormats supported:")
		fmt.Println("  192.168.1.0/24       CIDR notation")
		fmt.Println("  192.168.1.1-254      Range notation")
		fmt.Println("  192.168.1.1          Single IP (scans whole /24)")
		fmt.Println("\nExamples:")
		fmt.Println("  netscan -target 192.168.1.0/24")
		fmt.Println("  netscan -target 10.0.0.1-100")
		fmt.Println("  netscan -target 192.168.1.1 -workers 500")
		flag.PrintDefaults()
		return
	}

	// Common ports to probe for host discovery
	probePorts := []int{80, 443, 22, 21, 23, 25, 53, 110, 139, 445, 3389, 8080}

	ips, err := parseSubnet(*target)
	if err != nil {
		fmt.Printf("Error parsing target: %v\n", err)
		return
	}

	fmt.Println()
	fmt.Println("╔═══════════════════════════════════════════════════════════════╗")
	fmt.Println("║              NETWORK HOST DISCOVERY SCAN                      ║")
	fmt.Println("╚═══════════════════════════════════════════════════════════════╝")
	fmt.Printf("\nTarget Range: %s\n", *target)
	fmt.Printf("Total IPs to scan: %d\n", len(ips))
	fmt.Printf("Workers: %d concurrent\n", *workers)
	fmt.Printf("Timeout: %dms\n", *timeout)
	fmt.Printf("Probe ports: %v\n", probePorts)
	fmt.Println("\nScanning for live hosts...")

	start := time.Now()
	timeoutDuration := time.Duration(*timeout) * time.Millisecond
	hosts := scanSubnet(ips, *workers, timeoutDuration, probePorts)
	duration := time.Since(start)

	fmt.Println()
	fmt.Println("┌─────────────────────────────────────────────────────────────────┐")
	fmt.Println("│ DISCOVERED HOSTS                                                │")
	fmt.Println("├─────────────────────────────────────────────────────────────────┤")

	if len(hosts) == 0 {
		fmt.Println("│ No live hosts discovered                                        │")
	} else {
		fmt.Println("│ IP ADDRESS        HOSTNAME                      OPEN PORT       │")
		fmt.Println("│ ───────────────── ───────────────────────────── ─────────────── │")
		for _, h := range hosts {
			hostname := h.Hostname
			if hostname == "" {
				hostname = "-"
			}
			if len(hostname) > 29 {
				hostname = hostname[:26] + "..."
			}
			fmt.Printf("│ %-17s %-29s %-15s │\n", h.IP, hostname, fmt.Sprintf("%d/tcp", h.OpenPort))
		}
	}
	fmt.Println("└─────────────────────────────────────────────────────────────────┘")

	fmt.Printf("\nScan complete: %d hosts discovered out of %d scanned\n", len(hosts), len(ips))
	fmt.Printf("Time elapsed: %s\n", duration)
}
