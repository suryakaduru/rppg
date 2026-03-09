// Backend Configuration
// Automatically detect if we are running the frontend separately
const isRunningSeparately = window.location.port !== '8000' && window.location.port !== '';
const backendHost = window.location.hostname || '127.0.0.1';
const BACKEND_URL = (window.location.protocol.startsWith('http'))
    ? (isRunningSeparately ? `http://${backendHost}:8000` : window.location.origin)
    : "http://127.0.0.1:8000";

console.log(`[Pulse] Environment: ${window.location.protocol}, Port: ${window.location.port}`);
console.log(`[Pulse] Connecting to backend at: ${BACKEND_URL}`);

// Set the video stream source dynamically
function initStream() {
    const streamImg = document.getElementById('stream');
    if (streamImg) {
        // Append source to backend URL for absolute routing
        const src = `${BACKEND_URL}/video_feed`;
        console.log(`[Pulse] Stream source: ${src}`);
        streamImg.src = src;
    }
}
document.addEventListener('DOMContentLoaded', initStream);
// Execute immediately just in case
initStream();

// --- 60 SECONDS TEST LOGIC ---
let isTestActive = false;
let testStartTime = 0;
const TEST_DURATION_SEC = 60;
let sessionHRs = [];
let sessionConfs = [];

document.getElementById('start-btn').addEventListener('click', () => {
    if (isTestActive) return;
    isTestActive = true;
    testStartTime = Date.now();
    sessionHRs = [];
    sessionConfs = [];
    document.getElementById('start-btn').textContent = "Measuring (60s)...";
    document.getElementById('start-btn').style.background = "orange";
    document.getElementById('summary-modal').style.display = 'none';
    console.log("[Pulse] Started 60s measurement session.");
});

document.getElementById('close-summary-btn').addEventListener('click', () => {
    document.getElementById('summary-modal').style.display = 'none';
});

// Initialize Pulse Chart
const ctx = document.getElementById('pulseChart').getContext('2d');
const chartData = {
    labels: Array(150).fill(''),
    datasets: [
        {
            label: 'Filtered Pulse',
            data: Array(150).fill(0),
            borderColor: '#00f7ff', // vitallens Cyan
            borderWidth: 3,
            tension: 0.45,
            pointRadius: 0,
            fill: false,
            zIndex: 10
        },
        {
            label: 'Raw Signal',
            data: Array(150).fill(0),
            borderColor: 'rgba(0, 247, 255, 0.2)', // Faint Cyan
            borderWidth: 1,
            tension: 0.4,
            pointRadius: 0,
            fill: true,
            backgroundColor: 'rgba(0, 247, 255, 0.05)',
            zIndex: 1
        }
    ]
};

const pulseChart = new Chart(ctx, {
    type: 'line',
    data: chartData,
    options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
            y: { min: -1.1, max: 1.1, display: false },
            x: { display: false }
        },
        animation: { duration: 0 } // Real-time performance
    }
});

// Telemetry Polling
async function updateTelemetry() {
    try {
        const response = await fetch(`${BACKEND_URL}/telemetry`);
        const data = await response.json();

        // Update BPM
        const bpmEl = document.getElementById('bpm-value');
        if (data.bpm > 0) {
            bpmEl.textContent = data.bpm;
            bpmEl.classList.remove('loading');
        } else {
            bpmEl.textContent = '--';
        }

        // Update Confidence
        const confText = document.getElementById('conf-value');
        const confFill = document.getElementById('conf-fill');
        if (confText && confFill) {
            const percentage = Math.round(data.confidence * 100);
            confText.textContent = percentage + '%';
            confFill.style.width = percentage + '%';
        }

        // Update Status Badge
        const statusEl = document.getElementById('ai-status');
        if (statusEl) {
            statusEl.textContent = data.status;
            if (data.confidence > 0.4) {
                statusEl.style.backgroundColor = 'var(--accent-green)';
            } else if (data.confidence > 0.2) {
                statusEl.style.backgroundColor = 'orange';
            } else {
                statusEl.style.backgroundColor = 'var(--accent-blue)';
            }
        }

        // Update Chart with actual waveform
        if (data.waveform && data.waveform.length > 0) {
            chartData.datasets[0].data = data.waveform;

            // Raw signal for background comparison
            if (data.raw_waveform) {
                chartData.datasets[1].data = data.raw_waveform;
            }

            // Ensure labels match
            if (chartData.labels.length !== data.waveform.length) {
                chartData.labels = Array(data.waveform.length).fill('');
            }

            pulseChart.update('none'); // Update without animation for performance
        }

        // --- Handle Active Session ---
        if (isTestActive) {
            const elapsedMs = Date.now() - testStartTime;
            const remaining = Math.ceil(TEST_DURATION_SEC - (elapsedMs / 1000));

            if (remaining > 0) {
                document.getElementById('start-btn').textContent = `Measuring (${remaining}s)...`;
                if (data.bpm > 0 && data.confidence > 0.3) {
                    sessionHRs.push(data.bpm);
                    sessionConfs.push(data.confidence);
                }
            } else {
                // Finish session
                isTestActive = false;
                document.getElementById('start-btn').textContent = "Start 60s Test";
                document.getElementById('start-btn').style.background = "var(--accent-blue)";

                // Calculate Averages
                const avgHr = sessionHRs.length > 0 ? Math.round(sessionHRs.reduce((a, b) => a + b, 0) / sessionHRs.length) : "--";
                const avgConf = sessionConfs.length > 0 ? Math.round((sessionConfs.reduce((a, b) => a + b, 0) / sessionConfs.length) * 100) : "--";

                // Show Summary Modal
                document.getElementById('summary-bpm').textContent = avgHr;
                document.getElementById('summary-conf').textContent = `${avgConf}%`;
                document.getElementById('summary-modal').style.display = 'flex';
                console.log("[Pulse] Session completed.", { avgHr, avgConf });
            }
        }

    } catch (err) {
        console.error("Telemetry failed:", err);
        const statusEl = document.getElementById('ai-status');
        if (statusEl) {
            statusEl.textContent = "Offline";
            statusEl.style.backgroundColor = "gray";
        }
    }
}

let angle = 0;
function updateChart(bpm, confidence) {
    const frequency = (bpm > 0) ? (bpm / 60) * 0.2 : 0;
    const amplitude = (confidence > 0.4) ? 5 : 1;

    // Push new simulated point (sin wave for demo aesthetics)
    const newVal = Math.sin(angle) * amplitude + (Math.random() - 0.5);
    angle += frequency;

    chartData.datasets[0].data.push(newVal);
    chartData.datasets[0].data.shift();
    pulseChart.update();
}

// Start Polling
setInterval(updateTelemetry, 100); // 10Hz updates for UI
