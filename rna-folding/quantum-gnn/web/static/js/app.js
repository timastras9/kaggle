// Cyber Command Center - Frontend Logic
class CyberCommandCenter {
    constructor() {
        this.messageCount = 0;
        this.responseTimes = [];
        this.sessionStart = Date.now();
        this.pendingCommand = null;
        this.init();
    }

    init() {
        // Set initial time
        document.getElementById('init-time').textContent = this.formatTime(new Date());

        // Event listeners
        document.getElementById('send-btn').addEventListener('click', () => this.sendMessage());
        document.getElementById('user-input').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') this.sendMessage();
        });

        // Terminal input listener
        const terminalInput = document.getElementById('terminal-input');
        if (terminalInput) {
            terminalInput.addEventListener('keypress', (e) => {
                if (e.key === 'Enter') this.executeTerminalCommand();
            });
        }

        // Update session timer
        setInterval(() => this.updateSessionTime(), 1000);

        // Focus input
        document.getElementById('user-input').focus();
    }

    async sendMessage() {
        const input = document.getElementById('user-input');
        const message = input.value.trim();

        if (!message) return;

        // Add user message
        this.addMessage(message, 'user');
        input.value = '';

        // Show typing indicator
        this.showTyping(true);

        const startTime = Date.now();

        try {
            // Send to backend
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: message })
            });

            const data = await response.json();
            const responseTime = Date.now() - startTime;

            // Hide typing and show response
            this.showTyping(false);

            // Check if command needs confirmation (dangerous pentest commands)
            if (data.needs_confirm) {
                this.pendingCommand = data.pending_command;
                this.addConfirmationRequest(data.pending_command, data.response);
            }
            // Check if command was executed
            else if (data.executed) {
                this.addExecutedCommand(data.command, data.output, data.exec_error);
            } else {
                this.addMessage(data.response, 'bot');
            }

            // Update stats
            this.updateStats(responseTime);

        } catch (error) {
            this.showTyping(false);
            this.addMessage('ERROR: Unable to connect to neural interface. Check server status.', 'bot');
        }
    }

    addConfirmationRequest(command, message) {
        const chatMessages = document.getElementById('chat-messages');
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message bot confirmation';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content confirm-content';

        // Warning header
        const warningHeader = document.createElement('div');
        warningHeader.className = 'confirm-header';
        warningHeader.innerHTML = '<span class="warning-icon">⚠️</span> PENTEST COMMAND REQUIRES CONFIRMATION';
        contentDiv.appendChild(warningHeader);

        // Command display
        const cmdDisplay = document.createElement('div');
        cmdDisplay.className = 'confirm-command';
        cmdDisplay.innerHTML = `<span class="cmd-label">Command:</span> <code>${command}</code>`;
        contentDiv.appendChild(cmdDisplay);

        // Warning message
        const warningMsg = document.createElement('div');
        warningMsg.className = 'confirm-warning';
        warningMsg.textContent = 'This is a potentially dangerous operation. Only execute if you have proper authorization.';
        contentDiv.appendChild(warningMsg);

        // Buttons
        const btnContainer = document.createElement('div');
        btnContainer.className = 'confirm-buttons';

        const confirmBtn = document.createElement('button');
        confirmBtn.className = 'confirm-btn confirm-yes';
        confirmBtn.textContent = 'EXECUTE';
        confirmBtn.onclick = () => this.confirmExecution(command);

        const cancelBtn = document.createElement('button');
        cancelBtn.className = 'confirm-btn confirm-no';
        cancelBtn.textContent = 'CANCEL';
        cancelBtn.onclick = () => this.cancelExecution();

        btnContainer.appendChild(confirmBtn);
        btnContainer.appendChild(cancelBtn);
        contentDiv.appendChild(btnContainer);

        const timeDiv = document.createElement('div');
        timeDiv.className = 'message-time';
        timeDiv.textContent = this.formatTime(new Date());

        messageDiv.appendChild(contentDiv);
        messageDiv.appendChild(timeDiv);
        chatMessages.appendChild(messageDiv);

        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    async confirmExecution(command) {
        this.showTyping(true);
        this.addMessage(`Confirmed execution: ${command}`, 'user');

        try {
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: '', confirm: command })
            });

            const data = await response.json();
            this.showTyping(false);

            if (data.executed) {
                this.addExecutedCommand(data.command, data.output, data.exec_error);
            } else {
                this.addMessage(data.response, 'bot');
            }

            this.pendingCommand = null;

        } catch (error) {
            this.showTyping(false);
            this.addMessage('ERROR: Failed to execute confirmed command.', 'bot');
        }
    }

    cancelExecution() {
        this.addMessage('Command execution cancelled by user.', 'bot');
        this.pendingCommand = null;
    }

    async executeTerminalCommand() {
        const input = document.getElementById('terminal-input');
        const command = input.value.trim();

        if (!command) return;

        // Add to terminal history
        this.addTerminalLine(`$ ${command}`, 'input');
        input.value = '';

        try {
            const response = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: '', confirm: command })
            });

            const data = await response.json();

            if (data.executed) {
                if (data.output) {
                    this.addTerminalLine(data.output, 'output');
                }
                if (data.exec_error) {
                    this.addTerminalLine(`Error: ${data.exec_error}`, 'error');
                }
            } else {
                this.addTerminalLine('Command not executed. Server may not be in execute mode.', 'error');
            }
        } catch (error) {
            this.addTerminalLine('ERROR: Failed to execute command', 'error');
        }
    }

    addTerminalLine(text, type) {
        const terminalOutput = document.getElementById('terminal-output');
        if (!terminalOutput) return;

        const line = document.createElement('div');
        line.className = `terminal-line ${type}`;
        line.textContent = text;
        terminalOutput.appendChild(line);
        terminalOutput.scrollTop = terminalOutput.scrollHeight;
    }

    addMessage(text, type) {
        const chatMessages = document.getElementById('chat-messages');
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${type}`;

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        contentDiv.textContent = text;

        const timeDiv = document.createElement('div');
        timeDiv.className = 'message-time';
        timeDiv.textContent = this.formatTime(new Date());

        messageDiv.appendChild(contentDiv);
        messageDiv.appendChild(timeDiv);
        chatMessages.appendChild(messageDiv);

        // Scroll to bottom
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    addExecutedCommand(command, output, error) {
        const chatMessages = document.getElementById('chat-messages');
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message bot executed';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content terminal-output';

        // Command header
        const cmdHeader = document.createElement('div');
        cmdHeader.className = 'cmd-header';
        cmdHeader.innerHTML = `<span class="exec-label">EXECUTED</span> <span class="cmd-text">$ ${command}</span>`;
        contentDiv.appendChild(cmdHeader);

        // Output
        if (output) {
            const outputPre = document.createElement('pre');
            outputPre.className = 'cmd-output';
            outputPre.textContent = output;
            contentDiv.appendChild(outputPre);
        }

        // Error (if any)
        if (error) {
            const errorDiv = document.createElement('div');
            errorDiv.className = 'cmd-error';
            errorDiv.textContent = `Error: ${error}`;
            contentDiv.appendChild(errorDiv);
        }

        const timeDiv = document.createElement('div');
        timeDiv.className = 'message-time';
        timeDiv.textContent = this.formatTime(new Date());

        messageDiv.appendChild(contentDiv);
        messageDiv.appendChild(timeDiv);
        chatMessages.appendChild(messageDiv);

        // Scroll to bottom
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    showTyping(show) {
        const indicator = document.getElementById('typing-indicator');
        indicator.classList.toggle('active', show);
    }

    updateStats(responseTime) {
        this.messageCount++;
        this.responseTimes.push(responseTime);

        // Update message count
        document.getElementById('msg-count').textContent = this.messageCount;

        // Update average response time
        const avg = Math.round(this.responseTimes.reduce((a, b) => a + b, 0) / this.responseTimes.length);
        document.getElementById('avg-response').textContent = avg + 'ms';

        // Update chart
        this.updateChart();
    }

    updateChart() {
        const chart = document.getElementById('response-chart');
        chart.innerHTML = '';

        const maxTime = Math.max(...this.responseTimes, 100);
        const lastTen = this.responseTimes.slice(-10);

        lastTen.forEach((time, i) => {
            const bar = document.createElement('div');
            bar.className = 'chart-bar';
            bar.style.left = (i * 10) + '%';
            bar.style.height = (time / maxTime * 100) + '%';
            chart.appendChild(bar);
        });
    }

    updateSessionTime() {
        const elapsed = Math.floor((Date.now() - this.sessionStart) / 1000);
        const minutes = Math.floor(elapsed / 60).toString().padStart(2, '0');
        const seconds = (elapsed % 60).toString().padStart(2, '0');
        document.getElementById('session-time').textContent = `${minutes}:${seconds}`;
    }

    formatTime(date) {
        return date.toLocaleTimeString('en-US', {
            hour12: false,
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit'
        });
    }
}

// Quick command helper
function sendQuickCommand(query) {
    document.getElementById('user-input').value = query;
    app.sendMessage();
}

// Initialize app
const app = new CyberCommandCenter();
