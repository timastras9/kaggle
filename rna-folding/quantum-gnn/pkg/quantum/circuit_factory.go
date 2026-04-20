// pkg/quantum/circuit_factory.go
// Factory for creating quantum circuits (CPU or GPU)
package quantum

import (
	"fmt"
	"runtime"
	"sync"
)

// Global GPU configuration
var (
	useGPU   bool
	gpuMutex sync.RWMutex
)

// SetGPUEnabled sets whether to use GPU acceleration globally
func SetGPUEnabled(enabled bool) {
	gpuMutex.Lock()
	defer gpuMutex.Unlock()
	useGPU = enabled
	if enabled {
		fmt.Println("🚀 GPU acceleration enabled (Metal)")
	} else {
		fmt.Println("💻 Using CPU acceleration (12 threads)")
	}
}

// IsGPUEnabled returns whether GPU is enabled
func IsGPUEnabled() bool {
	gpuMutex.RLock()
	defer gpuMutex.RUnlock()
	return useGPU
}

// NewParallelCPUOrGPU creates a circuit using GPU if enabled, otherwise CPU
func NewParallelCPUOrGPU(numQubits int) (*ParallelCPU, error) {
	if IsGPUEnabled() {
		// Try GPU first (Metal on macOS)
		if runtime.GOOS == "darwin" {
			// Note: MetalGPU has a different interface, so for now we fall back to CPU
			// In production, you'd implement a wrapper or adapter
			fmt.Printf("⚠️  GPU backend not yet fully integrated, using CPU\n")
			return NewParallelCPU(numQubits)
		}
	}

	// Use CPU
	return NewParallelCPU(numQubits)
}
